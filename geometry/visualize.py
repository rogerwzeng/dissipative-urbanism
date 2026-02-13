#!/usr/bin/env python3
"""
Visualization utilities for Information Geometry analysis.

This module provides plotting functions for:
1. Fisher metric evolution over time
2. MSA trajectories on the manifold
3. Geodesic vs actual paths
4. Manifold tearing events
5. Geodesic deviation distributions
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings

# Try to import matplotlib, but don't fail if not available
try:
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    from matplotlib.patches import FancyArrowPatch
    from mpl_toolkits.mplot3d import Axes3D
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    warnings.warn("Matplotlib not available. Visualization functions disabled.")


def setup_plotting_style():
    """Configure matplotlib style for publication-quality figures."""
    if not HAS_MATPLOTLIB:
        return
    
    plt.style.use('seaborn-v0_8-whitegrid')
    mpl.rcParams['font.size'] = 10
    mpl.rcParams['axes.labelsize'] = 11
    mpl.rcParams['axes.titlesize'] = 12
    mpl.rcParams['xtick.labelsize'] = 9
    mpl.rcParams['ytick.labelsize'] = 9
    mpl.rcParams['legend.fontsize'] = 9
    mpl.rcParams['figure.titlesize'] = 13
    mpl.rcParams['figure.dpi'] = 100


def plot_fisher_metric_evolution(fisher_metrics: Dict[int, Dict],
                                 output_path: Optional[str] = None,
                                 figsize: Tuple[int, int] = (14, 10)):
    """
    Plot evolution of Fisher metric properties over time.
    
    Args:
        fisher_metrics: Dict mapping year -> metric data
        output_path: Path to save figure (if None, display)
        figsize: Figure size
    """
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available")
        return
    
    setup_plotting_style()
    
    years = sorted(fisher_metrics.keys())
    
    # Extract metrics
    condition_numbers = [fisher_metrics[y]['condition_number'] for y in years]
    scalar_curvatures = [fisher_metrics[y]['scalar_curvature'] for y in years]
    eigenvalues = np.array([fisher_metrics[y]['eigenvalues'] for y in years])
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # 1. Condition number
    ax = axes[0, 0]
    ax.plot(years, condition_numbers, 'o-', linewidth=2, markersize=6, color='#2E86AB')
    ax.set_xlabel('Year')
    ax.set_ylabel('Condition Number')
    ax.set_title('Fisher Metric Condition Number')
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
    
    # Highlight COVID period
    ax.axvspan(2020, 2021, alpha=0.2, color='red', label='COVID-19')
    ax.legend()
    
    # 2. Scalar curvature
    ax = axes[0, 1]
    ax.plot(years, scalar_curvatures, 'o-', linewidth=2, markersize=6, color='#A23B72')
    ax.set_xlabel('Year')
    ax.set_ylabel('Scalar Curvature')
    ax.set_title('Manifold Scalar Curvature')
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.axvspan(2020, 2021, alpha=0.2, color='red', label='COVID-19')
    ax.legend()
    
    # 3. Eigenvalues
    ax = axes[1, 0]
    colors = ['#F18F01', '#C73E1D', '#3B1F2B', '#95C623']
    for i in range(4):
        ax.plot(years, eigenvalues[:, i], 'o-', linewidth=2, markersize=5,
               color=colors[i], label=f'λ{i+1}')
    ax.set_xlabel('Year')
    ax.set_ylabel('Eigenvalue')
    ax.set_title('Fisher Metric Eigenvalues')
    ax.legend()
    ax.axvspan(2020, 2021, alpha=0.2, color='red')
    
    # 4. Eigenvalue ratio (anisotropy)
    ax = axes[1, 1]
    anisotropy = eigenvalues[:, -1] / eigenvalues[:, 0]
    ax.plot(years, anisotropy, 'o-', linewidth=2, markersize=6, color='#6A4C93')
    ax.set_xlabel('Year')
    ax.set_ylabel('λ_max / λ_min')
    ax.set_title('Metric Anisotropy')
    ax.axvspan(2020, 2021, alpha=0.2, color='red', label='COVID-19')
    ax.legend()
    
    plt.tight_layout()
    plt.suptitle('Fisher Information Metric Evolution', fontsize=14, y=1.02)
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {output_path}")
    else:
        plt.show()
    
    plt.close()


def plot_msa_trajectory(manifold, msa_code: str,
                       dims: Tuple[int, int] = (0, 1),
                       plot_geodesic: bool = True,
                       output_path: Optional[str] = None,
                       figsize: Tuple[int, int] = (12, 5)):
    """
    Plot MSA trajectory on the manifold.
    
    Args:
        manifold: DemographicManifold instance
        msa_code: MSA identifier
        dims: Which dimensions to plot (indices into THETA_NAMES)
        plot_geodesic: Whether to overlay geodesic
        output_path: Path to save figure
        figsize: Figure size
    """
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available")
        return
    
    setup_plotting_style()
    
    from .geodesic_solver import GeodesicSolver
    
    # Get trajectory
    traj = manifold.embed_trajectory(msa_code)
    theta = traj['theta']
    years = traj['years']
    
    dim_names = [manifold.THETA_NAMES[d] for d in dims]
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # 1. Trajectory in selected dimensions
    ax = axes[0]
    scatter = ax.scatter(theta[:, dims[0]], theta[:, dims[1]], 
                        c=years, cmap='viridis', s=50, alpha=0.7, edgecolors='black')
    ax.plot(theta[:, dims[0]], theta[:, dims[1]], 'k--', alpha=0.3, linewidth=1)
    
    # Add year labels
    for i, year in enumerate(years):
        if i % 3 == 0:  # Label every 3rd point
            ax.annotate(str(int(year)), 
                       (theta[i, dims[0]], theta[i, dims[1]]),
                       fontsize=7, alpha=0.7)
    
    ax.set_xlabel(dim_names[0].replace('_', ' ').title())
    ax.set_ylabel(dim_names[1].replace('_', ' ').title())
    ax.set_title(f"{traj['msa_name']} Trajectory")
    plt.colorbar(scatter, ax=ax, label='Year')
    
    # Plot geodesic if requested
    if plot_geodesic:
        solver = GeodesicSolver()
        g_func = lambda t: manifold.fisher_metric.compute_fisher_metric(t.reshape(1, -1))
        
        # Compute geodesic between endpoints
        v0 = theta[-1] - theta[0]
        result = solver.solve_geodesic(theta[0], v0, g_func, 
                                      t_span=(0, 1), n_points=len(theta))
        
        if result['success']:
            geodesic = result['theta']
            ax.plot(geodesic[:, dims[0]], geodesic[:, dims[1]], 
                   'r-', linewidth=2, alpha=0.6, label='Geodesic')
            ax.legend()
    
    # 2. All four dimensions over time
    ax = axes[1]
    colors = ['#F18F01', '#C73E1D', '#2E86AB', '#6A4C93']
    
    for i, name in enumerate(manifold.THETA_NAMES):
        # Normalize for visualization
        values = theta[:, i]
        values_norm = (values - values.min()) / (values.max() - values.min() + 1e-10)
        ax.plot(years, values_norm + i * 1.2, 'o-', color=colors[i], 
               linewidth=2, markersize=4, label=name.replace('_', ' ').title())
    
    ax.set_xlabel('Year')
    ax.set_ylabel('Normalized Value (offset for visibility)')
    ax.set_title('All Demographic Parameters')
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1))
    ax.set_yticks([])
    
    plt.tight_layout()
    plt.suptitle(f"MSA {msa_code}: {traj['msa_name']}", fontsize=13, y=1.02)
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {output_path}")
    else:
        plt.show()
    
    plt.close()


def plot_geodesic_deviation_distribution(msa_deviations: pd.DataFrame,
                                        output_path: Optional[str] = None,
                                        figsize: Tuple[int, int] = (14, 5)):
    """
    Plot distribution of geodesic deviations across MSAs.
    
    Args:
        msa_deviations: DataFrame from msa_geodesic_deviations.csv
        output_path: Path to save figure
        figsize: Figure size
    """
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available")
        return
    
    setup_plotting_style()
    
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # 1. Histogram of geodesic deviations
    ax = axes[0]
    data = msa_deviations['geodesic_deviation']
    ax.hist(data, bins=50, color='#2E86AB', alpha=0.7, edgecolor='black')
    ax.axvline(data.median(), color='red', linestyle='--', 
              linewidth=2, label=f'Median: {data.median():.1f}')
    ax.set_xlabel('Geodesic Deviation')
    ax.set_ylabel('Number of MSAs')
    ax.set_title('Distribution of Geodesic Deviations')
    ax.legend()
    ax.set_yscale('log')
    
    # 2. Histogram of geodesic efficiencies
    ax = axes[1]
    data = msa_deviations['geodesic_efficiency']
    ax.hist(data, bins=50, color='#A23B72', alpha=0.7, edgecolor='black')
    ax.axvline(data.median(), color='red', linestyle='--',
              linewidth=2, label=f'Median: {data.median():.3f}')
    ax.set_xlabel('Geodesic Efficiency')
    ax.set_ylabel('Number of MSAs')
    ax.set_title('Distribution of Geodesic Efficiencies')
    ax.legend()
    ax.set_xlim(0, 1)
    
    # 3. Scatter: Efficiency vs Deviation
    ax = axes[2]
    scatter = ax.scatter(msa_deviations['geodesic_deviation'],
                        msa_deviations['geodesic_efficiency'],
                        c=msa_deviations['n_years'], cmap='viridis',
                        alpha=0.6, edgecolors='black', linewidths=0.5)
    ax.set_xlabel('Geodesic Deviation')
    ax.set_ylabel('Geodesic Efficiency')
    ax.set_title('Efficiency vs Deviation (colored by years)')
    ax.set_xscale('log')
    plt.colorbar(scatter, ax=ax, label='Number of Years')
    
    plt.tight_layout()
    plt.suptitle('Geodesic Analysis Summary', fontsize=13, y=1.02)
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {output_path}")
    else:
        plt.show()
    
    plt.close()


def plot_tearing_timeline(tearing_events: List[Dict],
                         output_path: Optional[str] = None,
                         figsize: Tuple[int, int] = (12, 6)):
    """
    Plot timeline of manifold tearing events.
    
    Args:
        tearing_events: List of tearing event dictionaries
        output_path: Path to save figure
        figsize: Figure size
    """
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available")
        return
    
    setup_plotting_style()
    
    if len(tearing_events) == 0:
        print("No tearing events to plot")
        return
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Extract data
    years = [e['year'] for e in tearing_events]
    severities = [e['severity'] for e in tearing_events]
    frobenius = [e.get('frobenius_norm', 0) for e in tearing_events]
    
    # Create timeline
    ax.scatter(years, severities, s=[f*500 for f in frobenius],
              c=severities, cmap='Reds', alpha=0.7, edgecolors='black')
    
    # Add labels
    for i, (year, sev, event) in enumerate(zip(years, severities, tearing_events)):
        ax.annotate(f"{year}\n({sev:.3f})", 
                   (year, sev),
                   textcoords="offset points",
                   xytext=(0, 15), ha='center',
                   fontsize=8)
    
    # Mark known shocks
    shocks = {
        2008: 'Financial Crisis',
        2009: 'Great Recession',
        2020: 'COVID-19 Start'
    }
    
    for year, label in shocks.items():
        if min(years) <= year <= max(years):
            ax.axvline(year, color='red', linestyle='--', alpha=0.3)
            ax.text(year, max(severities)*0.9, label, rotation=90,
                   fontsize=8, color='red', alpha=0.7)
    
    ax.set_xlabel('Year')
    ax.set_ylabel('Tearing Severity')
    ax.set_title('Manifold Tearing Events Timeline')
    ax.set_xlim(min(years)-1, max(years)+1)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {output_path}")
    else:
        plt.show()
    
    plt.close()


def plot_major_msas_comparison(manifold, msa_codes: List[str],
                              output_path: Optional[str] = None,
                              figsize: Tuple[int, int] = (14, 10)):
    """
    Plot trajectories of major MSAs for comparison.
    
    Args:
        manifold: DemographicManifold instance
        msa_codes: List of MSA codes to plot
        output_path: Path to save figure
        figsize: Figure size
    """
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available")
        return
    
    setup_plotting_style()
    
    n_msas = len(msa_codes)
    n_cols = 2
    n_rows = (n_msas + 1) // 2
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten() if n_msas > 1 else [axes]
    
    colors = plt.cm.tab10(np.linspace(0, 1, 4))
    
    for idx, msa_code in enumerate(msa_codes):
        ax = axes[idx]
        
        try:
            traj = manifold.embed_trajectory(msa_code)
            theta = traj['theta']
            years = traj['years']
            
            # Normalize for comparison
            for i in range(4):
                values = theta[:, i]
                values_norm = (values - values.min()) / (values.max() - values.min() + 1e-10)
                ax.plot(years, values_norm, 'o-', color=colors[i], 
                       linewidth=2, markersize=4, 
                       label=manifold.THETA_NAMES[i].replace('_', ' ').title())
            
            ax.set_title(traj['msa_name'], fontsize=10)
            ax.set_xlabel('Year')
            ax.set_ylabel('Normalized Value')
            ax.legend(fontsize=7, loc='upper left')
            ax.set_ylim(-0.1, 1.1)
            
        except Exception as e:
            ax.text(0.5, 0.5, f'Error: {e}', ha='center', va='center',
                   transform=ax.transAxes)
            ax.set_title(f'MSA {msa_code}')
    
    # Hide unused subplots
    for idx in range(n_msas, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.suptitle('Major MSA Demographic Trajectories', fontsize=13, y=1.01)
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {output_path}")
    else:
        plt.show()
    
    plt.close()


def create_all_visualizations(data_dir: str = 'output/geometry',
                              output_dir: str = 'output/geometry/plots'):
    """
    Create all standard visualizations from analysis outputs.
    
    Args:
        data_dir: Directory containing analysis outputs
        output_dir: Directory to save plots
    """
    if not HAS_MATPLOTLIB:
        print("Matplotlib not available. Cannot create visualizations.")
        return
    
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print("Creating visualizations...")
    
    # 1. Fisher metric evolution
    if (data_dir / 'fisher_metrics_yearly.npy').exists():
        print("  Plotting Fisher metric evolution...")
        fisher_metrics = np.load(data_dir / 'fisher_metrics_yearly.npy', 
                                allow_pickle=True).item()
        plot_fisher_metric_evolution(
            fisher_metrics,
            output_path=output_dir / 'fisher_metric_evolution.png'
        )
    
    # 2. Geodesic deviation distribution
    if (data_dir / 'msa_geodesic_deviations.csv').exists():
        print("  Plotting geodesic deviation distribution...")
        msa_devs = pd.read_csv(data_dir / 'msa_geodesic_deviations.csv')
        plot_geodesic_deviation_distribution(
            msa_devs,
            output_path=output_dir / 'geodesic_deviation_distribution.png'
        )
    
    # 3. Tearing timeline
    if (data_dir / 'tearing_events.json').exists():
        print("  Plotting tearing timeline...")
        with open(data_dir / 'tearing_events.json') as f:
            tearing_data = json.load(f)
        plot_tearing_timeline(
            tearing_data['events'],
            output_path=output_dir / 'tearing_timeline.png'
        )
    
    print(f"\nVisualizations saved to {output_dir}")


# Example usage
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Create visualizations')
    parser.add_argument('--data-dir', default='output/geometry',
                       help='Directory with analysis outputs')
    parser.add_argument('--output-dir', default='output/geometry/plots',
                       help='Directory for plots')
    
    args = parser.parse_args()
    
    create_all_visualizations(args.data_dir, args.output_dir)
