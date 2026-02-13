"""
COVID-19 Shock Analysis
=======================

Analyze the impact of the COVID-19 pandemic (March 2020) on urban systems.

Research Questions:
1. Did COVID-19 induce bifurcations (non-adiabatic responses) vs resilience?
2. Which MSAs show "manifold tearing" - permanent shifts to new equilibria?
3. Are tech hubs (SF, Seattle) more susceptible to transformational shocks
   due to remote work transition?
4. Did Sun Belt MSAs experience adiabatic growth acceleration?

Expected Findings:
- Tech hubs (SF, Seattle): Non-adiabatic - permanent remote work shift
- NYC: Uncertain - partial recovery but structural changes
- Sun Belt (Austin, Phoenix, etc.): Adiabatic - continued growth trajectory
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
# Including both major metros and Sun Belt growth cities
TARGET_MSAS = {
    # Major coastal/tech hubs
    '35620': 'New York-Newark-Jersey City, NY-NJ-PA',
    '31080': 'Los Angeles-Long Beach-Anaheim, CA',
    '41860': 'San Francisco-Oakland-Berkeley, CA',
    '42660': 'Seattle-Tacoma-Bellevue, WA',
    '47900': 'Washington-Arlington-Alexandria, DC-VA-MD-WV',
    '14460': 'Boston-Cambridge-Newton, MA-NH',
    
    # Major inland metros
    '16980': 'Chicago-Naperville-Elgin, IL-IN-WI',
    '19100': 'Dallas-Fort Worth-Arlington, TX',
    '26420': 'Houston-Pasadena-The Woodlands, TX',
    '12060': 'Atlanta-Sandy Springs-Roswell, GA',
    '37980': 'Philadelphia-Camden-Wilmington, PA-NJ-DE-MD',
    '33100': 'Miami-Fort Lauderdale-West Palm Beach, FL',
    
    # Sun Belt growth cities (potentially adiabatic)
    '38060': 'Phoenix-Mesa-Chandler, AZ',
    '12420': 'Austin-Round Rock-San Marcos, TX',
    '45300': 'Tampa-St. Petersburg-Clearwater, FL',
    '36740': 'Orlando-Kissimmee-Sanford, FL',
    '19740': 'Denver-Aurora-Centennial, CO',
    '29820': 'Las Vegas-Henderson-North Las Vegas, NV',
    '40140': 'Riverside-San Bernardino-Ontario, CA',
}

# Additional Sun Belt MSAs that may be in the data
SUN_BELT_MSAS = [
    '41700',  # San Antonio-New Braunfels
    '12940',  # Baton Rouge
    '23540',  # Greenville-Anderson-Mauldin
    '16740',  # Charlotte-Concord-Gastonia
]

# COVID-19 Shock parameters
# Note: 2020 data is NOT AVAILABLE (gap year represents shock period)
# We analyze 2019 -> 2021 transition as the shock impact
SHOCK_YEAR = 2021  # First year after the gap (represents shock recovery)
ANALYSIS_WINDOW_PRE = 4  # Years before shock (2015-2019)
ANALYSIS_WINDOW_POST = 3  # Years after shock (2022-2024, excluding 2021 shock year)


def load_msa_data(data_path: str = '../../census_data/msa_aggregated_complete.csv') -> pd.DataFrame:
    """
    Load MSA aggregated data with all MSAs.
    
    The msa_aggregated_complete.csv has data from 2006-2024,
    providing sufficient coverage for COVID analysis.
    """
    df = pd.read_csv(data_path)
    
    # Convert msa_code to string for consistency
    df['msa_code'] = df['msa_code'].astype(str)
    
    # Filter for MSAs with population >= 500k in 2019 (major MSAs)
    data_2019 = df[df['year'] == 2019]
    major_msas = data_2019[data_2019['population'] >= 500000]['msa_code'].tolist()
    
    # Include target MSAs and major MSAs
    all_targets = list(TARGET_MSAS.keys()) + SUN_BELT_MSAS + major_msas
    all_targets = list(set(all_targets))  # Remove duplicates
    
    df = df[df['msa_code'].isin(all_targets)]
    
    return df


def load_msa_data_basic(data_path: str = '../../census_data/msa_aggregated_complete.csv') -> pd.DataFrame:
    """Load basic MSA aggregated data as fallback."""
    df = pd.read_csv(data_path)
    df['msa_code'] = df['msa_code'].astype(str)
    
    # Filter for MSAs with population >= 500k in 2019
    data_2019 = df[df['year'] == 2019]
    major_msas = data_2019[data_2019['population'] >= 500000]['msa_code'].tolist()
    
    all_targets = list(TARGET_MSAS.keys()) + SUN_BELT_MSAS + major_msas
    all_targets = list(set(all_targets))
    
    df = df[df['msa_code'].isin(all_targets)]
    
    return df


def analyze_msa_covid(msa_code: str, msa_name: str, data: pd.DataFrame) -> dict:
    """
    Analyze COVID-19 shock for a single MSA.
    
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
        Analysis results with detailed metrics
    """
    msa_data = data[data['msa_code'] == msa_code].copy()
    
    if len(msa_data) < 3:
        print(f"  Insufficient data for {msa_name}")
        return None
    
    # Filter to analysis window (2016-2024 for COVID)
    msa_data = msa_data[
        (msa_data['year'] >= SHOCK_YEAR - ANALYSIS_WINDOW_PRE) &
        (msa_data['year'] <= SHOCK_YEAR + ANALYSIS_WINDOW_POST)
    ].sort_values('year')
    
    if len(msa_data) < 5:
        print(f"  Insufficient data in analysis window for {msa_name}")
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
    shock_period = msa_data[msa_data['year'] == SHOCK_YEAR]
    
    # Additional COVID-specific metrics
    # 2020-2021 period (peak pandemic)
    pandemic_period = msa_data[msa_data['year'].isin([2020, 2021])]
    # 2022-2024 period (recovery)
    recovery_period = msa_data[msa_data['year'].isin([2022, 2023, 2024])]
    
    results = {
        'classification': classification,
        'ews': ews,
        'msa_data': msa_data,
        'pre_shock': {
            'mean_growth': pre_shock['growth_rate'].mean() if len(pre_shock) > 0 else np.nan,
            'std_growth': pre_shock['growth_rate'].std() if len(pre_shock) > 0 else np.nan,
            'mean_pop': pre_shock['population'].mean() if len(pre_shock) > 0 else np.nan,
            'trend_slope': np.polyfit(pre_shock['year'], pre_shock['population'], 1)[0] 
                          if len(pre_shock) >= 2 else np.nan,
        },
        'post_shock': {
            'mean_growth': post_shock['growth_rate'].mean() if len(post_shock) > 0 else np.nan,
            'std_growth': post_shock['growth_rate'].std() if len(post_shock) > 0 else np.nan,
            'mean_pop': post_shock['population'].mean() if len(post_shock) > 0 else np.nan,
            'trend_slope': np.polyfit(post_shock['year'], post_shock['population'], 1)[0] 
                          if len(post_shock) >= 2 else np.nan,
        },
        'pandemic_period': {
            'mean_growth': pandemic_period['growth_rate'].mean() if len(pandemic_period) > 0 else np.nan,
            'min_growth': pandemic_period['growth_rate'].min() if len(pandemic_period) > 0 else np.nan,
        },
        'recovery_period': {
            'mean_growth': recovery_period['growth_rate'].mean() if len(recovery_period) > 0 else np.nan,
            'trend_vs_pre': np.polyfit(recovery_period['year'], recovery_period['population'], 1)[0] 
                           if len(recovery_period) >= 2 else np.nan,
        },
        'shock_year_growth': shock_period['growth_rate'].values[0] 
                            if len(shock_period) > 0 else np.nan,
        'max_decline_year': msa_data.loc[msa_data['growth_rate'].idxmin(), 'year'] 
                           if not msa_data['growth_rate'].isna().all() else None,
        'max_decline_rate': msa_data['growth_rate'].min() 
                           if not msa_data['growth_rate'].isna().all() else np.nan,
    }
    
    return results


def create_classification_table(results: dict) -> pd.DataFrame:
    """Create summary table of COVID classifications."""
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
            'Pandemic_Growth_%': round(result['pandemic_period']['mean_growth'] * 100, 2) 
                                if not pd.isna(result['pandemic_period']['mean_growth']) else 'N/A',
            'Recovery_Growth_%': round(result['recovery_period']['mean_growth'] * 100, 2) 
                                if not pd.isna(result['recovery_period']['mean_growth']) else 'N/A',
            'Max_Decline_%': round(result['max_decline_rate'] * 100, 2) 
                            if not pd.isna(result['max_decline_rate']) else 'N/A',
            'Max_Decline_Year': result['max_decline_year'] if result['max_decline_year'] else 'N/A',
            'Trend_Change': round(cls.trend_change, 2) if not pd.isna(cls.trend_change) else 'N/A'
        })
    
    return pd.DataFrame(rows)


def visualize_covid_analysis(results: dict, output_dir: str = '../../output/shocks'):
    """Create visualizations for COVID-19 analysis."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Filter valid results
    valid_results = {k: v for k, v in results.items() if v is not None}
    n_msas = len(valid_results)
    
    # Figure 1: Population trajectories
    n_cols = 4
    n_rows = (n_msas + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()
    
    for idx, (msa_code, result) in enumerate(valid_results.items()):
        ax = axes[idx]
        data = result['msa_data']
        
        # Plot population trajectory
        ax.plot(data['year'], data['population'] / 1e6, 'b-', linewidth=2, marker='o', label='Population')
        
        # Mark shock year
        ax.axvline(SHOCK_YEAR, color='r', linestyle='--', alpha=0.7, label='COVID-19 Shock')
        
        # Color-code by period
        pre_data = data[data['year'] < SHOCK_YEAR]
        post_data = data[data['year'] > SHOCK_YEAR]
        
        # Pre-shock trend
        if len(pre_data) >= 2:
            z = np.polyfit(pre_data['year'], pre_data['population'], 1)
            p = np.poly1d(z)
            extended_years = np.arange(pre_data['year'].min(), SHOCK_YEAR + 5)
            ax.plot(extended_years, p(extended_years) / 1e6, 'g--', 
                   alpha=0.5, label='Pre-shock trend (extrapolated)')
        
        # Post-shock trend
        if len(post_data) >= 2:
            z = np.polyfit(post_data['year'], post_data['population'], 1)
            p = np.poly1d(z)
            ax.plot(post_data['year'], p(post_data['year']) / 1e6, 'm--', 
                   alpha=0.7, label='Post-shock trend')
        
        # Add classification annotation
        cls = result['classification']
        color = {'adiabatic': 'green', 'non_adiabatic': 'red', 'uncertain': 'gray'}.get(
            cls.shock_type.value, 'black'
        )
        ax.set_title(f"{cls.msa_name[:25]}...\n({cls.shock_type.value.upper()})", 
                    fontsize=9, color=color)
        ax.set_xlabel('Year', fontsize=8)
        ax.set_ylabel('Population (millions)', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, loc='best')
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_msas, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('COVID-19 Shock Analysis: Population Trajectories (2016-2024)', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/covid_population_trajectories.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Figure 2: Growth rate dynamics
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()
    
    for idx, (msa_code, result) in enumerate(valid_results.items()):
        ax = axes[idx]
        data = result['msa_data']
        
        # Plot growth rates with color coding
        colors = ['red' if y in [2020, 2021] else 'green' if y in [2022, 2023, 2024] 
                 else 'blue' for y in data['year']]
        ax.bar(data['year'], data['growth_rate'] * 100, color=colors, alpha=0.7)
        
        ax.axhline(0, color='k', linestyle='-', linewidth=0.5)
        ax.axvline(SHOCK_YEAR, color='r', linestyle='--', alpha=0.7)
        
        # Add pre-shock mean line
        pre_mean = result['pre_shock']['mean_growth'] * 100
        if not np.isnan(pre_mean):
            ax.axhline(pre_mean, color='g', linestyle=':', alpha=0.5, 
                      label=f'Pre-shock avg: {pre_mean:.1f}%')
        
        cls = result['classification']
        color = {'adiabatic': 'green', 'non_adiabatic': 'red', 'uncertain': 'gray'}.get(
            cls.shock_type.value, 'black'
        )
        ax.set_title(f"{cls.msa_name[:25]}...", fontsize=9, color=color)
        ax.set_xlabel('Year', fontsize=8)
        ax.set_ylabel('Growth Rate (%)', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, loc='best')
        ax.grid(True, alpha=0.3, axis='y')
    
    for idx in range(n_msas, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('COVID-19 Shock Analysis: Growth Rate Dynamics', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/covid_growth_rates.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Figure 3: Classification summary
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 12))
    
    # Classification counts
    classifications = [r['classification'].shock_type.value for r in valid_results.values()]
    cls_counts = pd.Series(classifications).value_counts()
    
    colors = {'adiabatic': 'green', 'non_adiabatic': 'red', 'uncertain': 'gray', 'no_shock': 'blue'}
    cls_counts.plot(kind='bar', ax=ax1, color=[colors.get(c, 'gray') for c in cls_counts.index])
    ax1.set_title('COVID-19 Shock Classification Distribution', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Shock Type')
    ax1.set_ylabel('Count')
    ax1.tick_params(axis='x', rotation=45)
    
    # Pre vs Post shock growth scatter
    pre_growth = []
    post_growth = []
    labels = []
    colors_scatter = []
    
    for msa_code, result in valid_results.items():
        pre = result['pre_shock']['mean_growth'] * 100
        post = result['recovery_period']['mean_growth'] * 100
        if not (pd.isna(pre) or pd.isna(post)):
            pre_growth.append(pre)
            post_growth.append(post)
            labels.append(result['classification'].msa_name[:10])
            cls = result['classification'].shock_type.value
            colors_scatter.append(colors.get(cls, 'gray'))
    
    ax2.scatter(pre_growth, post_growth, c=colors_scatter, s=100, alpha=0.7)
    ax2.plot([-2, 4], [-2, 4], 'k--', alpha=0.5, label='No change line')
    ax2.axhline(0, color='gray', linestyle='-', alpha=0.3)
    ax2.axvline(0, color='gray', linestyle='-', alpha=0.3)
    ax2.set_xlabel('Pre-COVID Growth (%)', fontsize=10)
    ax2.set_ylabel('Post-COVID Recovery Growth (%)', fontsize=10)
    ax2.set_title('Pre vs Post COVID Growth Rates', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Add labels
    for i, label in enumerate(labels):
        ax2.annotate(label, (pre_growth[i], post_growth[i]), 
                    fontsize=7, alpha=0.7)
    
    # Max decline by MSA
    msa_names = []
    max_declines = []
    bar_colors = []
    
    for msa_code, result in valid_results.items():
        msa_names.append(result['classification'].msa_name[:15])
        max_declines.append(result['max_decline_rate'] * 100)
        cls = result['classification'].shock_type.value
        bar_colors.append(colors.get(cls, 'gray'))
    
    ax3.barh(msa_names, max_declines, color=bar_colors)
    ax3.axvline(0, color='k', linestyle='-', alpha=0.7)
    ax3.set_xlabel('Max Decline (%)', fontsize=10)
    ax3.set_title('Maximum Population Decline by MSA', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='x')
    
    # Quench rates
    quench_rates = []
    for msa_code, result in valid_results.items():
        quench_rates.append(result['classification'].quench_rate)
    
    ax4.barh(msa_names, quench_rates, color=bar_colors)
    ax4.axvline(0.5, color='k', linestyle='--', alpha=0.7, label='Critical threshold')
    ax4.set_xlabel('Quench Rate Q', fontsize=10)
    ax4.set_title('Quench Rates by MSA', fontsize=12, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/covid_classification_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Visualizations saved to {output_dir}")


def main():
    """Main COVID analysis function."""
    print("=" * 70)
    print("COVID-19 SHOCK ANALYSIS")
    print("Dissipative Urbanism - Shock Detection and Classification")
    print("=" * 70)
    
    # Load data - use msa_aggregated which has all 386 MSAs
    print("\nLoading MSA data...")
    try:
        data = load_msa_data()
        n_msas = len(data['msa_code'].unique())
        print(f"Loaded data for {n_msas} major MSAs (>=500k population)")
        data_source = 'msa_aggregated'
    except FileNotFoundError as e:
        print(f"Error: Could not find data file ({e}). Check path.")
        return
    
    # Analyze each MSA
    print(f"\nAnalyzing COVID-19 shock impact (shock year: {SHOCK_YEAR})...")
    print(f"Analysis window: {SHOCK_YEAR - ANALYSIS_WINDOW_PRE} - {SHOCK_YEAR + ANALYSIS_WINDOW_POST}")
    
    results = {}
    
    # Get unique MSAs from data
    available_msas = data['msa_code'].unique()
    print(f"\nAvailable MSAs in data: {len(available_msas)}")
    
    for msa_code in available_msas:
        # Get MSA name
        msa_data = data[data['msa_code'] == msa_code]
        msa_name = msa_data['msa_name'].iloc[0] if 'msa_name' in msa_data.columns else f'MSA_{msa_code}'
        
        print(f"\n  Analyzing {msa_name}...")
        result = analyze_msa_covid(msa_code, msa_name, data)
        results[msa_code] = result
        
        if result:
            cls = result['classification']
            print(f"    Shock Type: {cls.shock_type.value.upper()}")
            print(f"    Confidence: {cls.confidence:.2f}")
            print(f"    Quench Rate: {cls.quench_rate:.4f}")
            print(f"    Bifurcation: {cls.bifurcation_detected}")
            print(f"    Recovery Time: {cls.recovery_time if cls.recovery_time else 'N/A'} years")
            print(f"    Max Decline: {result['max_decline_rate']*100:.2f}% in {result['max_decline_year']}")
    
    # Create classification table
    print("\n" + "=" * 70)
    print("CLASSIFICATION SUMMARY TABLE")
    print("=" * 70)
    
    classification_table = create_classification_table(results)
    print("\n" + classification_table.to_string(index=False))
    
    # Save results
    output_dir = '../../output/shocks'
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    classification_table.to_csv(f'{output_dir}/covid_classification_results.csv', index=False)
    print(f"\nClassification results saved to {output_dir}/covid_classification_results.csv")
    
    # Save EWS metrics for each MSA
    for msa_code, result in results.items():
        if result is not None:
            ews_df = result['ews']
            ews_df.to_csv(f'{output_dir}/covid_ews_{msa_code}.csv', index=False)
    
    # Create visualizations
    print("\nCreating visualizations...")
    visualize_covid_analysis(results, output_dir)
    
    # Summary statistics
    print("\n" + "=" * 70)
    print("KEY FINDINGS - COVID-19")
    print("=" * 70)
    
    valid_results = {k: v for k, v in results.items() if v is not None}
    
    adiabatic = [r for r in valid_results.values() 
                if r['classification'].shock_type == ShockType.ADIABATIC]
    non_adiabatic = [r for r in valid_results.values() 
                    if r['classification'].shock_type == ShockType.NON_ADIABATIC]
    uncertain = [r for r in valid_results.values() 
                if r['classification'].shock_type == ShockType.UNCERTAIN]
    
    print(f"\nTotal MSAs analyzed: {len(valid_results)}")
    print(f"Adiabatic (resilient) responses: {len(adiabatic)}")
    print(f"Non-adiabatic (transformational) responses: {len(non_adiabatic)}")
    print(f"Uncertain: {len(uncertain)}")
    
    # Tech hub analysis
    print("\n--- Tech Hub Analysis ---")
    tech_hubs = ['41860', '42660']  # SF, Seattle
    for code in tech_hubs:
        if code in valid_results:
            r = valid_results[code]
            print(f"\n{r['classification'].msa_name}:")
            print(f"  Type: {r['classification'].shock_type.value}")
            print(f"  Manifold tearing: {r['classification'].manifold_tearing}")
            print(f"  Permanent shift: {r['classification'].permanent_shift}")
    
    # NYC analysis
    if '35620' in valid_results:
        nyc = valid_results['35620']
        print(f"\n--- NYC Analysis ---")
        print(f"Type: {nyc['classification'].shock_type.value}")
        print(f"Pre-COVID growth: {nyc['pre_shock']['mean_growth']*100:.2f}%")
        print(f"Pandemic growth: {nyc['pandemic_period']['mean_growth']*100:.2f}%")
        print(f"Recovery growth: {nyc['recovery_period']['mean_growth']*100:.2f}%")
    
    # List non-adiabatic MSAs
    if non_adiabatic:
        print(f"\n--- MSAs with Non-Adiabatic (Transformational) Responses ---")
        for r in non_adiabatic:
            print(f"  - {r['classification'].msa_name}")
    
    print("\n" + "=" * 70)
    print("Analysis complete!")
    print("=" * 70)


if __name__ == '__main__':
    main()
