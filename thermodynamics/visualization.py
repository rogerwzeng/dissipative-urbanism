"""
Dissipative Urbanism: Visualization Utilities

Visualization functions for thermodynamic analysis results.
Generates plots for thesis figures.

Note: This module requires matplotlib. If not available, figures
will need to be generated externally.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, List, Tuple, Union
import warnings

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    plt = None


def check_matplotlib():
    """Check if matplotlib is available."""
    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib is required for visualization. Install with: pip install matplotlib")


def plot_entropy_production_timeseries(
    entropy_df: pd.DataFrame,
    msa_ids: Optional[List[str]] = None,
    figsize: Tuple[int, int] = (12, 6),
    save_path: Optional[Union[str, Path]] = None
):
    """
    Plot entropy production time series for selected MSAs.
    
    Parameters:
    -----------
    entropy_df : pd.DataFrame
        DataFrame with columns [year, msa_id, entropy_production, ...]
    msa_ids : list of str, optional
        MSAs to plot. If None, plots all.
    figsize : tuple
        Figure size (width, height)
    save_path : str or Path, optional
        Path to save figure
    """
    check_matplotlib()
    
    if msa_ids is None:
        msa_ids = entropy_df['msa_id'].unique()[:10]  # Limit to first 10
    
    fig, ax = plt.subplots(figsize=figsize)
    
    for msa in msa_ids:
        msa_data = entropy_df[entropy_df['msa_id'] == msa].sort_values('year')
        ax.plot(msa_data['year'], msa_data['entropy_production'], 
                marker='o', markersize=3, label=msa, alpha=0.7)
    
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel('Entropy Production σ (people/year)', fontsize=12)
    ax.set_title('Entropy Production Time Series', fontsize=14)
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure: {save_path}")
    
    return fig


def plot_lyapunov_analysis(
    lyapunov_df: pd.DataFrame,
    msa_id: str,
    figsize: Tuple[int, int] = (12, 8),
    save_path: Optional[Union[str, Path]] = None
):
    """
    Plot Lyapunov functional and dL/dt for a single MSA.
    
    Parameters:
    -----------
    lyapunov_df : pd.DataFrame
        DataFrame with columns [year, msa_id, lyapunov_L, dL_dt, ...]
    msa_id : str
        MSA to plot
    figsize : tuple
        Figure size
    save_path : str or Path, optional
        Path to save figure
    """
    check_matplotlib()
    
    msa_data = lyapunov_df[lyapunov_df['msa_id'] == msa_id].sort_values('year')
    
    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
    
    # Panel 1: Population and attractor
    ax = axes[0]
    ax.plot(msa_data['year'], msa_data['population'], 'b-', label='Population', marker='o', markersize=3)
    if 'attractor' in msa_data.columns:
        ax.plot(msa_data['year'], msa_data['attractor'], 'r--', label='Attractor', linewidth=2)
    ax.set_ylabel('Population', fontsize=11)
    ax.set_title(f'Lyapunov Analysis: {msa_id}', fontsize=14)
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    # Panel 2: Lyapunov functional
    ax = axes[1]
    ax.plot(msa_data['year'], msa_data['lyapunov_L'], 'g-', marker='o', markersize=3)
    ax.set_ylabel('L(t)', fontsize=11)
    ax.set_ylabel('Lyapunov Functional L(t)', fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Panel 3: dL/dt
    ax = axes[2]
    colors = ['green' if x < 0 else 'red' for x in msa_data['dL_dt']]
    ax.bar(msa_data['year'], msa_data['dL_dt'], color=colors, alpha=0.6, width=0.8)
    ax.set_ylabel('dL/dt', fontsize=11)
    ax.set_xlabel('Year', fontsize=12)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax.grid(True, alpha=0.3)
    
    # Legend for dL/dt
    green_patch = mpatches.Patch(color='green', alpha=0.6, label='Convergent (dL/dt < 0)')
    red_patch = mpatches.Patch(color='red', alpha=0.6, label='Divergent (dL/dt > 0)')
    ax.legend(handles=[green_patch, red_patch], loc='best')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure: {save_path}")
    
    return fig


def plot_regime_classification(
    classification_df: pd.DataFrame,
    figsize: Tuple[int, int] = (14, 6),
    save_path: Optional[Union[str, Path]] = None
):
    """
    Plot regime classification summary.
    
    Parameters:
    -----------
    classification_df : pd.DataFrame
        DataFrame with classification results
    figsize : tuple
        Figure size
    save_path : str or Path, optional
        Path to save figure
    """
    check_matplotlib()
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Left panel: Regime distribution
    ax = axes[0]
    regime_counts = classification_df['regime'].value_counts()
    colors = ['#d62728', '#ff7f0e', '#2ca02c', '#1f77b4']
    regime_counts.plot(kind='bar', ax=ax, color=colors[:len(regime_counts)])
    ax.set_xlabel('Regime', fontsize=12)
    ax.set_ylabel('Number of MSAs', fontsize=12)
    ax.set_title('Regime Distribution', fontsize=14)
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Right panel: η distribution
    ax = axes[1]
    eta_values = classification_df['eta'].values
    eta_values = eta_values[~np.isnan(eta_values)]
    eta_values = eta_values[eta_values > 0]  # Positive only for log scale
    
    ax.hist(np.log10(eta_values), bins=20, color='steelblue', edgecolor='black', alpha=0.7)
    ax.set_xlabel('log₁₀(η)', fontsize=12)
    ax.set_ylabel('Number of MSAs', fontsize=12)
    ax.set_title('Dynamic Order Ratio Distribution', fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add regime threshold lines
    ax.axvline(x=0, color='red', linestyle='--', alpha=0.5, label='η=1')
    ax.axvline(x=1, color='orange', linestyle='--', alpha=0.5, label='η=10')
    ax.axvline(x=2, color='green', linestyle='--', alpha=0.5, label='η=100')
    ax.legend(loc='best')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure: {save_path}")
    
    return fig


def plot_dissipative_structure_map(
    classification_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    figsize: Tuple[int, int] = (14, 10),
    save_path: Optional[Union[str, Path]] = None
):
    """
    Plot map of dissipative structure classification.
    
    Note: This is a simplified scatter plot. For publication-quality
    maps, use GIS software or cartopy.
    
    Parameters:
    -----------
    classification_df : pd.DataFrame
        Classification results
    metadata_df : pd.DataFrame
        MSA metadata with longitude and latitude
    figsize : tuple
        Figure size
    save_path : str or Path, optional
        Path to save figure
    """
    check_matplotlib()
    
    # Merge data
    merged = classification_df.merge(metadata_df, on='msa_id', how='left')
    
    if 'longitude' not in merged.columns or 'latitude' not in merged.columns:
        raise ValueError("Metadata must include 'longitude' and 'latitude' columns")
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot by regime
    regimes = merged['regime'].unique()
    colors = {'static_disordered': '#d62728', 
              'weakly_dissipative': '#ff7f0e',
              'dissipative_structure': '#2ca02c',
              'highly_organized': '#1f77b4'}
    
    for regime in regimes:
        subset = merged[merged['regime'] == regime]
        ax.scatter(subset['longitude'], subset['latitude'], 
                  c=colors.get(regime, 'gray'), label=regime, 
                  s=100, alpha=0.7, edgecolors='black')
    
    ax.set_xlabel('Longitude', fontsize=12)
    ax.set_ylabel('Latitude', fontsize=12)
    ax.set_title('Dissipative Structure Classification by Location', fontsize=14)
    ax.legend(loc='best', title='Regime')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure: {save_path}")
    
    return fig


def plot_entropy_flow_diagram(
    flow_matrix: np.ndarray,
    populations: np.ndarray,
    msa_names: Optional[List[str]] = None,
    figsize: Tuple[int, int] = (10, 10),
    save_path: Optional[Union[str, Path]] = None
):
    """
    Plot flow diagram showing entropy production contributions.
    
    Parameters:
    -----------
    flow_matrix : np.ndarray
        Migration flow matrix
    populations : np.ndarray
        Population vector
    msa_names : list of str, optional
        Names for MSAs
    figsize : tuple
        Figure size
    save_path : str or Path, optional
        Path to save figure
    """
    check_matplotlib()
    
    from .entropy_production import compute_entropy_production
    
    # Compute contributions
    sigma, details = compute_entropy_production(
        flow_matrix, populations, return_components=True
    )
    
    n = len(populations)
    if msa_names is None:
        msa_names = [f"MSA_{i}" for i in range(n)]
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Left: Heatmap of entropy contributions
    ax = axes[0]
    contributions = details['entropy_contributions']
    im = ax.imshow(contributions, cmap='RdBu_r', aspect='auto')
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(msa_names, rotation=45, ha='right')
    ax.set_yticklabels(msa_names)
    ax.set_xlabel('Destination', fontsize=11)
    ax.set_ylabel('Origin', fontsize=11)
    ax.set_title('Entropy Production Contributions\nJ_ij × X_ij', fontsize=12)
    plt.colorbar(im, ax=ax, label='Contribution')
    
    # Right: Bar chart of per-region entropy production
    ax = axes[1]
    sigma_per_region = details['sigma_per_region']
    colors = ['green' if s > 0 else 'red' for s in sigma_per_region]
    ax.barh(range(n), sigma_per_region, color=colors, alpha=0.7, edgecolor='black')
    ax.set_yticks(range(n))
    ax.set_yticklabels(msa_names)
    ax.set_xlabel('Entropy Production σ_i', fontsize=11)
    ax.set_title(f'Per-Region Entropy Production\nTotal σ = {sigma:.1f}', fontsize=12)
    ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure: {save_path}")
    
    return fig


def generate_thesis_figures(
    output_dir: Union[str, Path],
    entropy_df: Optional[pd.DataFrame] = None,
    lyapunov_df: Optional[pd.DataFrame] = None,
    classification_df: Optional[pd.DataFrame] = None,
    metadata_df: Optional[pd.DataFrame] = None
):
    """
    Generate all figures for the thesis.
    
    Parameters:
    -----------
    output_dir : str or Path
        Directory to save figures
    entropy_df : pd.DataFrame, optional
        Entropy production results
    lyapunov_df : pd.DataFrame, optional
        Lyapunov analysis results
    classification_df : pd.DataFrame, optional
        Classification results
    metadata_df : pd.DataFrame, optional
        MSA metadata
    """
    check_matplotlib()
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    figures_generated = []
    
    # Figure 1: Entropy production time series
    if entropy_df is not None:
        fig = plot_entropy_production_timeseries(
            entropy_df,
            save_path=output_dir / "figure_1_entropy_timeseries.png"
        )
        figures_generated.append("figure_1_entropy_timeseries.png")
        plt.close(fig)
    
    # Figure 2: Lyapunov analysis example
    if lyapunov_df is not None:
        sample_msa = lyapunov_df['msa_id'].unique()[0]
        fig = plot_lyapunov_analysis(
            lyapunov_df,
            sample_msa,
            save_path=output_dir / "figure_2_lyapunov_analysis.png"
        )
        figures_generated.append("figure_2_lyapunov_analysis.png")
        plt.close(fig)
    
    # Figure 3: Regime classification
    if classification_df is not None:
        fig = plot_regime_classification(
            classification_df,
            save_path=output_dir / "figure_3_regime_classification.png"
        )
        figures_generated.append("figure_3_regime_classification.png")
        plt.close(fig)
    
    # Figure 4: Geographic distribution
    if classification_df is not None and metadata_df is not None:
        try:
            fig = plot_dissipative_structure_map(
                classification_df,
                metadata_df,
                save_path=output_dir / "figure_4_geographic_distribution.png"
            )
            figures_generated.append("figure_4_geographic_distribution.png")
            plt.close(fig)
        except ValueError as e:
            print(f"Skipping geographic plot: {e}")
    
    print(f"\nGenerated {len(figures_generated)} figures in {output_dir}:")
    for fig in figures_generated:
        print(f"  - {fig}")
    
    return figures_generated


if __name__ == "__main__":
    print("=" * 70)
    print("DISSIPATIVE URBANISM - VISUALIZATION MODULE")
    print("=" * 70)
    
    if not HAS_MATPLOTLIB:
        print("\nmatplotlib not available. Install with: pip install matplotlib")
    else:
        print(f"\nmatplotlib version: {plt.matplotlib.__version__}")
        print("\nAvailable functions:")
        print("  - plot_entropy_production_timeseries()")
        print("  - plot_lyapunov_analysis()")
        print("  - plot_regime_classification()")
        print("  - plot_dissipative_structure_map()")
        print("  - plot_entropy_flow_diagram()")
        print("  - generate_thesis_figures()")
