#!/usr/bin/env python3
"""
Main Analysis Script for Information Geometry of Demographic Flows

This script runs the complete information geometric analysis pipeline on
the MSA demographic data, producing:
1. Fisher metric time series
2. Geodesic distance comparisons
3. Manifold tearing detection (COVID-19 analysis)
4. Geodesic deviation metrics for each MSA

Usage:
------
    python run_analysis.py [--data PATH] [--output PATH]

Output:
-------
- fisher_metrics_yearly.npy: Fisher metrics g_μν(t) for each year
- geodesic_distances.csv: Geodesic vs actual distances
- tearing_events.json: Detected manifold tearing events
- msa_geodesic_deviations.csv: Per-MSA deviation metrics
"""

import numpy as np
import pandas as pd
import json
import argparse
import warnings
from pathlib import Path
from typing import Dict, List
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.geometry import (
    FisherMetric,
    GeodesicSolver,
    DemographicManifold,
    GeodesicValidator,
    ManifoldTearingDetector
)


class DemographicGeometryAnalysis:
    """
    Complete analysis pipeline for demographic information geometry.
    """
    
    def __init__(self, data_path: str, output_dir: str = 'output'):
        """
        Initialize analysis pipeline.
        
        Args:
            data_path: Path to demographic_profiles_complete.csv
            output_dir: Directory for output files
        """
        self.data_path = Path(data_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        # Load data
        print(f"Loading data from {data_path}...")
        self.data = pd.read_csv(data_path)
        print(f"Loaded {len(self.data)} records for {self.data['msa_code'].nunique()} MSAs")
        print(f"Years: {self.data['year'].min()} - {self.data['year'].max()}")
        
        # Initialize components
        self.manifold = DemographicManifold(self.data)
        self.fisher = FisherMetric()
        self.solver = GeodesicSolver()
        self.validator = GeodesicValidator(self.manifold)
        self.tearing_detector = ManifoldTearingDetector(self.manifold)
        
        # Results storage
        self.fisher_metrics = {}
        self.geodesic_results = []
        self.tearing_events = []
        self.msa_deviations = []
        
    def compute_yearly_fisher_metrics(self):
        """
        Compute Fisher information metric g_μν for each year.
        """
        print("\n" + "=" * 70)
        print("COMPUTING FISHER METRICS BY YEAR")
        print("=" * 70)
        
        years = sorted(self.manifold.years)
        
        for year in years:
            year_data = self.data[self.data['year'] == year]
            
            if len(year_data) == 0:
                continue
            
            # Extract demographic parameters
            theta = year_data[self.manifold.THETA_NAMES].values
            
            # Compute Fisher metric
            g = self.fisher.compute_fisher_metric(theta, method='empirical')
            
            # Compute eigenvalues and condition number
            eigenvalues, eigenvectors = self.fisher.compute_metric_eigenvalues(g)
            condition_number = self.fisher.condition_number(g)
            
            # Store results
            self.fisher_metrics[year] = {
                'metric': g,
                'eigenvalues': eigenvalues,
                'eigenvectors': eigenvectors,
                'condition_number': condition_number,
                'scalar_curvature': self.fisher.compute_scalar_curvature(g)
            }
            
            print(f"\nYear {year}:")
            print(f"  Fisher metric condition number: {condition_number:.4f}")
            print(f"  Eigenvalues: {eigenvalues}")
            print(f"  Scalar curvature: {self.fisher_metrics[year]['scalar_curvature']:.6f}")
        
        # Save Fisher metrics
        output_file = self.output_dir / 'fisher_metrics_yearly.npy'
        np.save(output_file, self.fisher_metrics)
        print(f"\nSaved Fisher metrics to {output_file}")
        
        # Create summary CSV
        summary_data = []
        for year, metrics in self.fisher_metrics.items():
            summary_data.append({
                'year': year,
                'condition_number': metrics['condition_number'],
                'scalar_curvature': metrics['scalar_curvature'],
                'eigenvalue_1': metrics['eigenvalues'][0],
                'eigenvalue_2': metrics['eigenvalues'][1],
                'eigenvalue_3': metrics['eigenvalues'][2],
                'eigenvalue_4': metrics['eigenvalues'][3]
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv(self.output_dir / 'fisher_metrics_summary.csv', index=False)
        print(f"Saved Fisher metrics summary to {self.output_dir / 'fisher_metrics_summary.csv'}")
        
        return self.fisher_metrics
    
    def compute_geodesic_distances(self, sample_msas: int = None):
        """
        Compute geodesic distances vs actual demographic distances.
        
        Args:
            sample_msas: Number of MSAs to sample (None = all)
        """
        print("\n" + "=" * 70)
        print("COMPUTING GEODESIC DISTANCES")
        print("=" * 70)
        
        msas = self.manifold.msa_codes
        if sample_msas:
            msas = np.random.choice(msas, min(sample_msas, len(msas)), replace=False)
        
        results = []
        
        for msa_code in msas:
            try:
                # Get trajectory
                trajectory = self.manifold.embed_trajectory(msa_code)
                theta = trajectory['theta']
                years = trajectory['years']
                
                if len(theta) < 2:
                    continue
                
                # Compute actual path length (Euclidean)
                actual_length_euclid = np.sum(np.sqrt(np.sum(np.diff(theta, axis=0)**2, axis=1)))
                
                # Compute geodesic distance between endpoints
                g_func = lambda t: self.fisher.compute_fisher_metric(t.reshape(1, -1))
                geodesic_dist = self.solver.compute_geodesic_distance(
                    theta[0], theta[-1], g_func, method='shortest_path'
                )
                
                # Compute actual path length (Riemannian)
                actual_length_riemann = self.manifold.compute_trajectory_length(
                    trajectory, method='riemannian'
                )
                
                # Geodesic efficiency
                efficiency = geodesic_dist / actual_length_riemann if actual_length_riemann > 0 else 1.0
                
                results.append({
                    'msa_code': msa_code,
                    'msa_name': trajectory['msa_name'],
                    'start_year': years[0],
                    'end_year': years[-1],
                    'n_years': len(years),
                    'euclidean_distance': actual_length_euclid,
                    'riemannian_distance': actual_length_riemann,
                    'geodesic_distance': geodesic_dist,
                    'geodesic_efficiency': efficiency,
                    'start_density': theta[0, 0],
                    'end_density': theta[-1, 0],
                    'start_gini': theta[0, 2],
                    'end_gini': theta[-1, 2]
                })
                
            except Exception as e:
                warnings.warn(f"Failed to process MSA {msa_code}: {e}")
        
        self.geodesic_results = pd.DataFrame(results)
        
        # Save results
        output_file = self.output_dir / 'geodesic_distances.csv'
        self.geodesic_results.to_csv(output_file, index=False)
        print(f"\nSaved geodesic distances for {len(results)} MSAs to {output_file}")
        
        # Print summary statistics
        print("\nSummary Statistics:")
        print(f"  Mean geodesic efficiency: {self.geodesic_results['geodesic_efficiency'].mean():.4f}")
        print(f"  Std geodesic efficiency: {self.geodesic_results['geodesic_efficiency'].std():.4f}")
        print(f"  Min efficiency: {self.geodesic_results['geodesic_efficiency'].min():.4f}")
        print(f"  Max efficiency: {self.geodesic_results['geodesic_efficiency'].max():.4f}")
        
        return self.geodesic_results
    
    def detect_manifold_tearing(self):
        """
        Detect manifold tearing events and correlate with historical shocks.
        """
        print("\n" + "=" * 70)
        print("DETECTING MANIFOLD TEARING")
        print("=" * 70)
        
        # Detect tearing events
        events = self.tearing_detector.detect_manifold_tearing(
            threshold_percentile=90.0,
            min_severity=0.05
        )
        
        print(f"\nDetected {len(events)} tearing events")
        
        for i, event in enumerate(events, 1):
            print(f"\nEvent {i}: Year {event.year}")
            print(f"  Severity: {event.severity:.4f}")
            print(f"  Curvature jump: {event.curvature_jump:.4f}")
            print(f"  Eigenvalue shift: {event.eigenvalue_shift:.4f}")
            
            # Compute detailed severity
            severity_metrics = self.tearing_detector.compute_tearing_severity(
                event.metric_before, event.metric_after
            )
            print(f"  Frobenius norm: {severity_metrics['frobenius_norm']:.4f}")
            print(f"  Information change: {severity_metrics['information_change']:.4f}")
        
        # Correlate with known shocks
        correlations = self.tearing_detector.correlate_tearing_with_shocks(
            events, tolerance_years=1.0
        )
        
        print("\n" + "-" * 70)
        print("SHOCK CORRELATIONS")
        print("-" * 70)
        
        for shock, corr in correlations['event_correlations'].items():
            print(f"\n{shock} ({corr['shock_year']}):")
            print(f"  Correlated: {corr['is_correlated']}")
            print(f"  Closest tearing: {corr['closest_tearing_year']}")
            print(f"  Significance: {corr['significance']}")
        
        # COVID-specific analysis
        print("\n" + "-" * 70)
        print("COVID-19 SPECIFIC ANALYSIS")
        print("-" * 70)
        
        covid_analysis = self.tearing_detector.detect_covid_tearing()
        if 'error' not in covid_analysis:
            sev = covid_analysis['tearing_severity']
            print(f"\nPre-COVID years: {covid_analysis['pre_covid_years']}")
            print(f"COVID years: {covid_analysis['covid_years']}")
            print(f"Frobenius norm: {sev['frobenius_norm']:.4f}")
            print(f"Spectral norm: {sev['spectral_norm']:.4f}")
            print(f"Information change: {sev['information_change']:.4f}")
            print(f"Eigenvalue shift: {sev['eigenvalue_shift']:.4f}")
            print(f"Condition change: {sev['condition_change']:.4f}")
            print(f"Significant tearing: {covid_analysis['is_significant']}")
        
        # Save tearing events
        events_data = []
        for event in events:
            events_data.append({
                'year': event.year,
                'severity': event.severity,
                'curvature_jump': event.curvature_jump,
                'eigenvalue_shift': event.eigenvalue_shift,
                'recovery_year': event.recovery_year,
                'n_affected_msas': len(event.affected_msas)
            })
        
        with open(self.output_dir / 'tearing_events.json', 'w') as f:
            json.dump({
                'events': events_data,
                'shock_correlations': correlations,
                'covid_analysis': {
                    k: v for k, v in covid_analysis.items() 
                    if k != 'tearing_severity' or isinstance(v, (int, float, bool, str, list))
                } if 'error' not in covid_analysis else covid_analysis
            }, f, indent=2, default=str)
        
        print(f"\nSaved tearing events to {self.output_dir / 'tearing_events.json'}")
        
        # Save full report
        report = self.tearing_detector.generate_tearing_report()
        with open(self.output_dir / 'tearing_report.txt', 'w') as f:
            f.write(report)
        print(f"Saved tearing report to {self.output_dir / 'tearing_report.txt'}")
        
        return events, correlations
    
    def compute_msa_geodesic_deviations(self, sample_msas: int = None):
        """
        Compute geodesic deviation metrics for each MSA.
        
        Args:
            sample_msas: Number of MSAs to sample (None = all)
        """
        print("\n" + "=" * 70)
        print("COMPUTING MSA GEODESIC DEVIATIONS")
        print("=" * 70)
        
        msas = self.manifold.msa_codes
        if sample_msas:
            msas = np.random.choice(msas, min(sample_msas, len(msas)), replace=False)
        
        results = []
        
        for i, msa_code in enumerate(msas):
            if (i + 1) % 50 == 0:
                print(f"  Processing MSA {i+1}/{len(msas)}...")
            
            try:
                # Test geodesic hypothesis
                test_result = self.validator.test_geodesic_hypothesis(
                    msa_code,
                    null_model='randomized',
                    n_permutations=100  # Reduced for speed
                )
                
                # Compute straightness
                straightness = self.validator.compute_trajectory_straightness(msa_code)
                
                results.append({
                    'msa_code': test_result.msa_code,
                    'msa_name': test_result.msa_name,
                    'geodesic_deviation': test_result.geodesic_deviation,
                    'geodesic_efficiency': test_result.geodesic_efficiency,
                    'actual_path_length': test_result.actual_path_length,
                    'geodesic_distance': test_result.geodesic_distance,
                    'p_value': test_result.p_value,
                    'is_geodesic': test_result.is_geodesic,
                    'trajectory_straightness': straightness,
                    'null_model': test_result.null_model
                })
                
            except Exception as e:
                warnings.warn(f"Failed to analyze MSA {msa_code}: {e}")
        
        self.msa_deviations = pd.DataFrame(results)
        
        # Save results
        output_file = self.output_dir / 'msa_geodesic_deviations.csv'
        self.msa_deviations.to_csv(output_file, index=False)
        print(f"\nSaved geodesic deviations for {len(results)} MSAs to {output_file}")
        
        # Print summary
        print("\nSummary Statistics:")
        print(f"  MSAs following geodesic (p<0.05): {self.msa_deviations['is_geodesic'].sum()}")
        print(f"  Mean geodesic deviation: {self.msa_deviations['geodesic_deviation'].mean():.4f}")
        print(f"  Mean efficiency: {self.msa_deviations['geodesic_efficiency'].mean():.4f}")
        print(f"  Mean straightness: {self.msa_deviations['trajectory_straightness'].mean():.4f}")
        
        # Identify outliers
        print("\nMSAs with highest geodesic deviation (external forcing likely):")
        top_deviants = self.msa_deviations.nlargest(10, 'geodesic_deviation')
        print(top_deviants[['msa_name', 'geodesic_deviation', 'geodesic_efficiency', 'is_geodesic']].to_string())
        
        print("\nMost geodesic MSAs:")
        top_geodesic = self.msa_deviations.nsmallest(10, 'geodesic_deviation')
        print(top_geodesic[['msa_name', 'geodesic_deviation', 'geodesic_efficiency', 'is_geodesic']].to_string())
        
        return self.msa_deviations
    
    def identify_forced_deviations(self):
        """
        Identify MSAs with significant external forcing.
        """
        print("\n" + "=" * 70)
        print("IDENTIFYING FORCED DEVIATIONS")
        print("=" * 70)
        
        deviations = self.validator.identify_forced_deviations(
            threshold=1.5
        )
        
        n_forced = deviations['forced_deviation'].sum()
        print(f"\nFound {n_forced} MSAs with significant forced deviations")
        
        if n_forced > 0:
            print("\nTop MSAs with forced deviations:")
            print(deviations[deviations['forced_deviation']][
                ['msa_name', 'geodesic_deviation', 'geodesic_efficiency', 'deviation_zscore']
            ].head(20).to_string())
        
        # Save results
        output_file = self.output_dir / 'forced_deviations.csv'
        deviations.to_csv(output_file, index=False)
        print(f"\nSaved forced deviations to {output_file}")
        
        return deviations
    
    def generate_summary_report(self):
        """
        Generate comprehensive summary report.
        """
        print("\n" + "=" * 70)
        print("GENERATING SUMMARY REPORT")
        print("=" * 70)
        
        report_lines = []
        report_lines.append("INFORMATION GEOMETRY ANALYSIS SUMMARY")
        report_lines.append("=" * 70)
        report_lines.append("")
        
        # Data summary
        report_lines.append("DATA SUMMARY")
        report_lines.append("-" * 70)
        report_lines.append(f"Total MSAs: {self.data['msa_code'].nunique()}")
        report_lines.append(f"Total records: {len(self.data)}")
        report_lines.append(f"Years: {self.data['year'].min()} - {self.data['year'].max()}")
        report_lines.append("")
        
        # Fisher metrics
        if self.fisher_metrics:
            report_lines.append("FISHER METRICS")
            report_lines.append("-" * 70)
            avg_cond = np.mean([m['condition_number'] for m in self.fisher_metrics.values()])
            report_lines.append(f"Average condition number: {avg_cond:.4f}")
            
            # Find year with highest condition number
            max_cond_year = max(self.fisher_metrics.items(), 
                              key=lambda x: x[1]['condition_number'])
            report_lines.append(f"Highest condition number: {max_cond_year[0]} "
                              f"({max_cond_year[1]['condition_number']:.4f})")
            report_lines.append("")
        
        # Geodesic results
        if len(self.geodesic_results) > 0:
            report_lines.append("GEODESIC ANALYSIS")
            report_lines.append("-" * 70)
            report_lines.append(f"MSAs analyzed: {len(self.geodesic_results)}")
            report_lines.append(f"Mean geodesic efficiency: "
                              f"{self.geodesic_results['geodesic_efficiency'].mean():.4f}")
            report_lines.append(f"Std geodesic efficiency: "
                              f"{self.geodesic_results['geodesic_efficiency'].std():.4f}")
            report_lines.append("")
        
        # MSA deviations
        if len(self.msa_deviations) > 0:
            report_lines.append("GEODESIC HYPOTHESIS TESTING")
            report_lines.append("-" * 70)
            report_lines.append(f"MSAs tested: {len(self.msa_deviations)}")
            report_lines.append(f"Following geodesic (p<0.05): "
                              f"{self.msa_deviations['is_geodesic'].sum()}")
            report_lines.append(f"Proportion geodesic: "
                              f"{self.msa_deviations['is_geodesic'].mean():.2%}")
            report_lines.append("")
        
        # Key findings
        report_lines.append("KEY FINDINGS")
        report_lines.append("-" * 70)
        
        if len(self.msa_deviations) > 0:
            # Most geodesic
            most_geodesic = self.msa_deviations.loc[
                self.msa_deviations['geodesic_deviation'].idxmin()
            ]
            report_lines.append(f"Most geodesic MSA: {most_geodesic['msa_name']} "
                              f"(deviation={most_geodesic['geodesic_deviation']:.4f})")
            
            # Most forced
            most_forced = self.msa_deviations.loc[
                self.msa_deviations['geodesic_deviation'].idxmax()
            ]
            report_lines.append(f"Most forced MSA: {most_forced['msa_name']} "
                              f"(deviation={most_forced['geodesic_deviation']:.4f})")
        
        report_lines.append("")
        report_lines.append("=" * 70)
        
        report_text = "\n".join(report_lines)
        
        # Save report
        output_file = self.output_dir / 'analysis_summary.txt'
        with open(output_file, 'w') as f:
            f.write(report_text)
        
        print(f"Saved summary report to {output_file}")
        print("\n" + report_text)
        
        return report_text
    
    def run_full_analysis(self, sample_msas: int = None):
        """
        Run complete analysis pipeline.
        
        Args:
            sample_msas: Number of MSAs to sample (None = all)
        """
        print("\n" + "=" * 70)
        print("STARTING FULL INFORMATION GEOMETRY ANALYSIS")
        print("=" * 70)
        
        # Step 1: Compute Fisher metrics
        self.compute_yearly_fisher_metrics()
        
        # Step 2: Compute geodesic distances
        self.compute_geodesic_distances(sample_msas=sample_msas)
        
        # Step 3: Detect manifold tearing
        self.detect_manifold_tearing()
        
        # Step 4: Compute MSA geodesic deviations
        self.compute_msa_geodesic_deviations(sample_msas=sample_msas)
        
        # Step 5: Identify forced deviations
        self.identify_forced_deviations()
        
        # Step 6: Generate summary report
        self.generate_summary_report()
        
        print("\n" + "=" * 70)
        print("ANALYSIS COMPLETE")
        print("=" * 70)
        print(f"\nResults saved to: {self.output_dir.absolute()}")
        print("\nOutput files:")
        for f in sorted(self.output_dir.glob('*')):
            print(f"  - {f.name}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Information Geometry Analysis of Demographic Flows'
    )
    parser.add_argument(
        '--data',
        type=str,
        default='census_data/demographic_profiles_complete.csv',
        help='Path to demographic data CSV'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='output/geometry',
        help='Output directory'
    )
    parser.add_argument(
        '--sample-msas',
        type=int,
        default=None,
        help='Number of MSAs to sample (default: all)'
    )
    parser.add_argument(
        '--quick',
        action='store_true',
        help='Run quick analysis with sampled MSAs'
    )
    
    args = parser.parse_args()
    
    # Adjust for quick mode
    if args.quick and args.sample_msas is None:
        args.sample_msas = 50
    
    # Run analysis
    analysis = DemographicGeometryAnalysis(args.data, args.output)
    analysis.run_full_analysis(sample_msas=args.sample_msas)


if __name__ == "__main__":
    main()
