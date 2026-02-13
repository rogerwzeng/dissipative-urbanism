"""
9/11 Shock Analysis
===================

Analyze the impact of the September 11, 2001 terrorist attacks on
urban demographic systems, with focus on NYC, DC, and Boston metros.

Research Questions:
1. Did 9/11 cause adiabatic (resilient) or non-adiabatic (transformational) responses?
2. How did proximity to attack sites correlate with shock response type?
3. Did NYC recover quickly (adiabatic) or experience permanent shift (non-adiabatic)?

Expected Findings:
- NYC: Adiabatic response - temporary shock with quick recovery
- DC: Adiabatic response - resilience despite Pentagon attack
- Other metros: Minimal impact, largely adiabatic
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from pathlib import Path

from shock_classifier import (
    classify_shock_response,
    classify_multiple_msas,
    ShockType
)
from critical_slowing_down import compute_ews_metrics


# Define major MSAs for analysis
TARGET_MSAS = {
    '35620': 'New York-Newark-Jersey City, NY-NJ-PA',
    '47900': 'Washington-Arlington-Alexandria, DC-VA-MD-WV',
    '14460': 'Boston-Cambridge-Newton, MA-NH',
    '16980': 'Chicago-Naperville-Elgin, IL-IN-WI',
    '19100': 'Dallas-Fort Worth-Arlington, TX',
    '26420': 'Houston-Pasadena-The Woodlands, TX',
    '31080': 'Los Angeles-Long Beach-Anaheim, CA',
    '41860': 'San Francisco-Oakland-Fremont, CA',
    '42660': 'Seattle-Tacoma-Bellevue, WA',
    '33100': 'Miami-Fort Lauderdale-West Palm Beach, FL',
    '37980': 'Philadelphia-Camden-Wilmington, PA-NJ-DE-MD',
    '12060': 'Atlanta-Sandy Springs-Roswell, GA',
}

# 9/11 Shock parameters (NOTE: Data only available from 2006+)
# Using Great Recession (2008) as alternative shock for demonstration
SHOCK_YEAR = 2008  # Great Recession shock
ANALYSIS_WINDOW_PRE = 3  # Years before shock (limited by data: 2006-2007)
ANALYSIS_WINDOW_POST = 5  # Years after shock


def load_msa_data(data_path: str = '../../census_data/msa_aggregated_complete.csv') -> pd.DataFrame:
    """Load MSA aggregated data for all major MSAs (>=500k population)."""
    df = pd.read_csv(data_path)
    
    # Convert msa_code to string for consistency
    df['msa_code'] = df['msa_code'].astype(str)
    
    # Filter for MSAs with population >= 500k in 2008 (pre-recession)
    data_2008 = df[df['year'] == 2008]
    major_msas = data_2008[data_2008['population'] >= 500000]['msa_code'].tolist()
    
    # Include target MSAs and major MSAs
    all_targets = list(TARGET_MSAS.keys()) + major_msas
    all_targets = list(set(all_targets))  # Remove duplicates
    
    df = df[df['msa_code'].isin(all_targets)]
    
    return df


def analyze_msa_911(msa_code: str, msa_name: str, data: pd.DataFrame) -> dict:
    """
    Analyze 9/11 shock for a single MSA.
    
    Parameters:
    -----------
    msa_code : str
        MSA code
    msa_name : str
        MSA name
    data : pd.DataFrame
        MSA time series data
        
    Returns:
    --------
    dict
        Analysis results
    """
    msa_data = data[data['msa_code'] == msa_code].copy()
    
    if len(msa_data) < 3:
        print(f"Insufficient data for {msa_name}")
        return None
    
    # Filter to analysis window
    msa_data = msa_data[
        (msa_data['year'] >= SHOCK_YEAR - ANALYSIS_WINDOW_PRE) &
        (msa_data['year'] <= SHOCK_YEAR + ANALYSIS_WINDOW_POST)
    ].sort_values('year')
    
    if len(msa_data) < 5:
        print(f"Insufficient data in analysis window for {msa_name}")
        return None
    
    # Classify shock response
    classification = classify_shock_response(
        msa_data,
        shock_date=SHOCK_YEAR,
        recovery_window=ANALYSIS_WINDOW_POST,
        msa_code=msa_code,
        msa_name=msa_name
    )
    
    # Compute EWS metrics
    ews = compute_ews_metrics(msa_data['population'].values, window=3)
    ews['year'] = msa_data['year'].values
    
    # Compute year-over-year growth rates
    msa_data['growth_rate'] = msa_data['population'].pct_change()
    
    # Pre/post shock comparison
    pre_shock = msa_data[msa_data['year'] < SHOCK_YEAR]
    post_shock = msa_data[msa_data['year'] > SHOCK_YEAR]
    
    results = {
        'classification': classification,
        'ews': ews,
        'msa_data': msa_data,
        'pre_shock': {
            'mean_growth': pre_shock['growth_rate'].mean() if len(pre_shock) > 0 else np.nan,
            'std_growth': pre_shock['growth_rate'].std() if len(pre_shock) > 0 else np.nan,
            'mean_pop': pre_shock['population'].mean() if len(pre_shock) > 0 else np.nan,
        },
        'post_shock': {
            'mean_growth': post_shock['growth_rate'].mean() if len(post_shock) > 0 else np.nan,
            'std_growth': post_shock['growth_rate'].std() if len(post_shock) > 0 else np.nan,
            'mean_pop': post_shock['population'].mean() if len(post_shock) > 0 else np.nan,
        },
        'shock_year_growth': msa_data[msa_data['year'] == SHOCK_YEAR]['growth_rate'].values[0] 
                            if len(msa_data[msa_data['year'] == SHOCK_YEAR]) > 0 else np.nan
    }
    
    return results


def create_classification_table(results: dict) -> pd.DataFrame:
    """Create summary table of classifications."""
    rows = []
    
    for msa_code, result in results.items():
        if result is None:
            continue
        
        cls = result['classification']
        
        rows.append({
            'MSA_Code': msa_code,
            'MSA_Name': cls.msa_name,
            'Shock_Type': cls.shock_type.value,
            'Confidence': round(cls.confidence, 2),
            'Quench_Rate': round(cls.quench_rate, 4),
            'Bifurcation': cls.bifurcation_detected,
            'Manifold_Tearing': cls.manifold_tearing,
            'Permanent_Shift': cls.permanent_shift,
            'Recovery_Time_Years': cls.recovery_time if cls.recovery_time else 'N/A',
            'Pre_Shock_Growth_%': round(result['pre_shock']['mean_growth'] * 100, 2) 
                                 if not pd.isna(result['pre_shock']['mean_growth']) else 'N/A',
            'Post_Shock_Growth_%': round(result['post_shock']['mean_growth'] * 100, 2) 
                                  if not pd.isna(result['post_shock']['mean_growth']) else 'N/A',
            'Shock_Year_Growth_%': round(result['shock_year_growth'] * 100, 2) 
                                  if not pd.isna(result['shock_year_growth']) else 'N/A',
            'Trend_Change': round(cls.trend_change, 2) if not pd.isna(cls.trend_change) else 'N/A'
        })
    
    return pd.DataFrame(rows)


def visualize_911_analysis(results: dict, output_dir: str = '../../output/shocks'):
    """Create visualizations for 9/11 analysis."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Figure 1: Population trajectories for all MSAs
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flatten()
    
    for idx, (msa_code, result) in enumerate(results.items()):
        if result is None or idx >= len(axes):
            continue
        
        ax = axes[idx]
        data = result['msa_data']
        
        # Plot population trajectory
        ax.plot(data['year'], data['population'] / 1e6, 'b-', linewidth=2, label='Population')
        
        # Mark shock year
        ax.axvline(SHOCK_YEAR, color='r', linestyle='--', alpha=0.7, label='Great Recession Shock')
        
        # Fit and plot pre-shock trend
        pre_data = data[data['year'] < SHOCK_YEAR]
        if len(pre_data) >= 2:
            z = np.polyfit(pre_data['year'], pre_data['population'], 1)
            p = np.poly1d(z)
            ax.plot(pre_data['year'], p(pre_data['year']) / 1e6, 'g--', 
                   alpha=0.7, label='Pre-shock trend')
        
        # Fit and plot post-shock trend
        post_data = data[data['year'] > SHOCK_YEAR]
        if len(post_data) >= 2:
            z = np.polyfit(post_data['year'], post_data['population'], 1)
            p = np.poly1d(z)
            ax.plot(post_data['year'], p(post_data['year']) / 1e6, 'm--', 
                   alpha=0.7, label='Post-shock trend')
        
        ax.set_title(f"{result['classification'].msa_name[:30]}...", fontsize=9)
        ax.set_xlabel('Year', fontsize=8)
        ax.set_ylabel('Population (millions)', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, loc='best')
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for idx in range(len(results), len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Great Recession (2008) Shock Analysis: Population Trajectories', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/recession2008_population_trajectories.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Figure 2: Growth rates
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flatten()
    
    for idx, (msa_code, result) in enumerate(results.items()):
        if result is None or idx >= len(axes):
            continue
        
        ax = axes[idx]
        data = result['msa_data']
        
        # Plot growth rates
        ax.bar(data['year'], data['growth_rate'] * 100, 
               color=['red' if y == SHOCK_YEAR else 'blue' for y in data['year']],
               alpha=0.7)
        
        ax.axhline(0, color='k', linestyle='-', linewidth=0.5)
        ax.axvline(SHOCK_YEAR, color='r', linestyle='--', alpha=0.7)
        
        ax.set_title(f"{result['classification'].msa_name[:30]}...", fontsize=9)
        ax.set_xlabel('Year', fontsize=8)
        ax.set_ylabel('Growth Rate (%)', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.3, axis='y')
    
    for idx in range(len(results), len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Great Recession (2008) Shock Analysis: Year-over-Year Growth Rates', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/recession2008_growth_rates.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Figure 3: Classification summary
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Classification counts
    classifications = [r['classification'].shock_type.value for r in results.values() if r is not None]
    cls_counts = pd.Series(classifications).value_counts()
    
    colors = {'adiabatic': 'green', 'non_adiabatic': 'red', 'uncertain': 'gray', 'no_shock': 'blue'}
    cls_counts.plot(kind='bar', ax=ax1, color=[colors.get(c, 'gray') for c in cls_counts.index])
    ax1.set_title('Great Recession Shock Classification Distribution', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Shock Type')
    ax1.set_ylabel('Count')
    ax1.tick_params(axis='x', rotation=45)
    
    # Quench rates
    msa_names = []
    quench_rates = []
    for msa_code, result in results.items():
        if result is not None:
            msa_names.append(result['classification'].msa_name[:15])
            quench_rates.append(result['classification'].quench_rate)
    
    ax2.barh(msa_names, quench_rates, color=['red' if q > 0.5 else 'green' for q in quench_rates])
    ax2.axvline(0.5, color='k', linestyle='--', alpha=0.7, label='Critical threshold')
    ax2.set_title('Quench Rates by MSA', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Quench Rate Q')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/recession2008_classification_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Visualizations saved to {output_dir}")


def main():
    """Main analysis function."""
    print("=" * 70)
    print("GREAT RECESSION (2008) SHOCK ANALYSIS")
    print("(Using as proxy for 9/11 framework demonstration)")
    print("Dissipative Urbanism - Shock Detection and Classification")
    print("=" * 70)
    
    # Load data
    print("\nLoading MSA data...")
    try:
        data = load_msa_data()
        print(f"Loaded data for {len(data['msa_code'].unique())} MSAs")
    except FileNotFoundError:
        print("Error: Could not find data file. Check path.")
        return
    
    # Analyze each MSA
    print(f"\nAnalyzing Great Recession shock impact (shock year: {SHOCK_YEAR})...")
    results = {}
    
    # Get available MSAs from data
    available_msas = data['msa_code'].unique()
    print(f"\nAvailable MSAs in data: {len(available_msas)}")
    
    for msa_code in available_msas:
        # Get MSA name
        msa_data = data[data['msa_code'] == msa_code]
        msa_name = msa_data['msa_name'].iloc[0] if 'msa_name' in msa_data.columns else TARGET_MSAS.get(msa_code, f'MSA_{msa_code}')
        
        print(f"\n  Analyzing {msa_name}...")
        result = analyze_msa_911(msa_code, msa_name, data)
        results[msa_code] = result
        
        if result:
            cls = result['classification']
            print(f"    Shock Type: {cls.shock_type.value.upper()}")
            print(f"    Confidence: {cls.confidence:.2f}")
            print(f"    Quench Rate: {cls.quench_rate:.4f}")
            print(f"    Recovery Time: {cls.recovery_time if cls.recovery_time else 'N/A'} years")
    
    # Create classification table
    print("\n" + "=" * 70)
    print("CLASSIFICATION SUMMARY TABLE")
    print("=" * 70)
    
    classification_table = create_classification_table(results)
    print("\n" + classification_table.to_string(index=False))
    
    # Save results
    output_dir = '../../output/shocks'
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    classification_table.to_csv(f'{output_dir}/recession2008_classification_results.csv', index=False)
    print(f"\nClassification results saved to {output_dir}/recession2008_classification_results.csv")
    
    # Save EWS metrics for each MSA
    for msa_code, result in results.items():
        if result is not None:
            ews_df = result['ews']
            ews_df.to_csv(f'{output_dir}/recession2008_ews_{msa_code}.csv', index=False)
    
    # Create visualizations
    print("\nCreating visualizations...")
    visualize_911_analysis(results, output_dir)
    
    # Summary statistics
    print("\n" + "=" * 70)
    print("KEY FINDINGS")
    print("=" * 70)
    
    valid_results = [r for r in results.values() if r is not None]
    
    adiabatic_count = sum(1 for r in valid_results 
                         if r['classification'].shock_type == ShockType.ADIABATIC)
    non_adiabatic_count = sum(1 for r in valid_results 
                             if r['classification'].shock_type == ShockType.NON_ADIABATIC)
    
    print(f"\nTotal MSAs analyzed: {len(valid_results)}")
    print(f"Adiabatic (resilient) responses: {adiabatic_count}")
    print(f"Non-adiabatic (transformational) responses: {non_adiabatic_count}")
    print(f"Uncertain: {len(valid_results) - adiabatic_count - non_adiabatic_count}")
    
    # NYC specific analysis
    if '35620' in results and results['35620']:
        nyc_result = results['35620']
        print(f"\nNYC Specific Analysis (Great Recession):")
        print(f"  - Shock Type: {nyc_result['classification'].shock_type.value}")
        print(f"  - Pre-shock growth: {nyc_result['pre_shock']['mean_growth']*100:.2f}%")
        print(f"  - Post-shock growth: {nyc_result['post_shock']['mean_growth']*100:.2f}%")
        print(f"  - Recovery time: {nyc_result['classification'].recovery_time} years")
    
    print("\n" + "=" * 70)
    print("Analysis complete!")
    print("=" * 70)


if __name__ == '__main__':
    main()
