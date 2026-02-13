"""
Shock Comparison: 9/11 vs COVID-19
==================================

Side-by-side comparison of urban system responses to the 9/11 and COVID-19 shocks.

This module provides:
1. Statistical comparison of shock types between events
2. Taxonomy of urban shock responses
3. Identification of MSAs susceptible to transformational shocks
4. Network visualization of shock propagation

Research Questions:
1. Did COVID-19 cause more bifurcations than 9/11?
2. Which MSAs were resilient to both shocks vs transformed by both?
3. What characteristics predict non-adiabatic responses?
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False
from pathlib import Path
from scipy import stats
from typing import Dict, List, Tuple, Optional
import warnings

from shock_classifier import ShockType


def load_classification_results(output_dir: str = '../../output/shocks') -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load classification results from both shock analyses."""
    # Try Great Recession (2008) data first (used as proxy for 9/11 framework)
    try:
        df_recession = pd.read_csv(f'{output_dir}/recession2008_classification_results.csv')
    except FileNotFoundError:
        # Fall back to 9/11 if available
        try:
            df_recession = pd.read_csv(f'{output_dir}/911_classification_results.csv')
        except FileNotFoundError:
            print("Warning: Recession classification results not found. Run shock_analysis_911.py first.")
            df_recession = pd.DataFrame()
    
    try:
        df_covid = pd.read_csv(f'{output_dir}/covid_classification_results.csv')
    except FileNotFoundError:
        print("Warning: COVID classification results not found. Run shock_analysis_covid.py first.")
        df_covid = pd.DataFrame()
    
    return df_recession, df_covid


def create_comparison_table(df_911: pd.DataFrame, df_covid: pd.DataFrame) -> pd.DataFrame:
    """
    Create side-by-side comparison table for MSAs analyzed in both shocks.
    
    Parameters:
    -----------
    df_911 : pd.DataFrame
        9/11 classification results
    df_covid : pd.DataFrame
        COVID classification results
        
    Returns:
    --------
    pd.DataFrame
        Comparison table with both shocks
    """
    if df_911.empty or df_covid.empty:
        print("Insufficient data for comparison")
        return pd.DataFrame()
    
    # Merge on MSA code
    comparison = df_911.merge(
        df_covid, 
        on='MSA_Code', 
        suffixes=('_911', '_COVID'),
        how='outer'
    )
    
    # Create summary columns
    comparison['Both_Adiabatic'] = (
        (comparison['Shock_Type_911'] == 'adiabatic') & 
        (comparison['Shock_Type_COVID'] == 'adiabatic')
    )
    comparison['Both_NonAdiabatic'] = (
        (comparison['Shock_Type_911'] == 'non_adiabatic') & 
        (comparison['Shock_Type_COVID'] == 'non_adiabatic')
    )
    comparison['Resilient_to_Both'] = comparison['Both_Adiabatic']
    comparison['Transformed_by_Either'] = (
        (comparison['Shock_Type_911'] == 'non_adiabatic') | 
        (comparison['Shock_Type_COVID'] == 'non_adiabatic')
    )
    
    # Shock severity comparison
    comparison['COVID_More_Severe'] = (
        comparison['Quench_Rate_COVID'] > comparison['Quench_Rate_911']
    )
    
    return comparison


def compare_shock_types(df_911: pd.DataFrame, df_covid: pd.DataFrame) -> Dict:
    """
    Statistical comparison of shock type distributions.
    
    Parameters:
    -----------
    df_911 : pd.DataFrame
        9/11 results
    df_covid : pd.DataFrame
        COVID results
        
    Returns:
    --------
    dict
        Statistical test results
    """
    if df_911.empty or df_covid.empty:
        return {}
    
    # Count by type
    types_911 = df_911['Shock_Type'].value_counts()
    types_covid = df_covid['Shock_Type'].value_counts()
    
    # Ensure both have same categories
    all_types = ['adiabatic', 'non_adiabatic', 'uncertain']
    counts_911 = [types_911.get(t, 0) for t in all_types]
    counts_covid = [types_covid.get(t, 0) for t in all_types]
    
    # Chi-square test for independence
    contingency = np.array([counts_911, counts_covid])
    
    # Only run test if sufficient data
    if contingency.sum() > 0 and (contingency > 0).sum() >= 4:
        chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
    else:
        chi2, p_value, dof, expected = np.nan, np.nan, 2, np.zeros((2, 3))
    
    # Effect size (Cramér's V)
    n = contingency.sum()
    cramers_v = np.sqrt(chi2 / (n * (min(contingency.shape) - 1))) if n > 0 and chi2 > 0 else 0
    
    # Proportion tests
    prop_adiabatic_911 = types_911.get('adiabatic', 0) / len(df_911) if len(df_911) > 0 else 0
    prop_adiabatic_covid = types_covid.get('adiabatic', 0) / len(df_covid) if len(df_covid) > 0 else 0
    
    return {
        'counts_911': dict(types_911),
        'counts_covid': dict(types_covid),
        'chi2': chi2,
        'p_value': p_value,
        'cramers_v': cramers_v,
        'prop_adiabatic_911': prop_adiabatic_911,
        'prop_adiabatic_covid': prop_adiabatic_covid,
        'contingency_table': contingency
    }


def create_shock_taxonomy(comparison: pd.DataFrame) -> pd.DataFrame:
    """
    Create taxonomy of urban shock responses.
    
    Categories:
    1. Resilient (adiabatic to both)
    2. Transformed (non-adiabatic to either)
    3. Hardened (non-adiabatic to 9/11, adiabatic to COVID)
    4. Vulnerable (adiabatic to 9/11, non-adiabatic to COVID)
    5. Uncertain
    
    Parameters:
    -----------
    comparison : pd.DataFrame
        Comparison table
        
    Returns:
    --------
    pd.DataFrame
        Taxonomy classification for each MSA
    """
    if comparison.empty:
        return pd.DataFrame()
    
    def classify_taxonomy(row):
        """Classify MSA into taxonomy category."""
        type_911 = row.get('Shock_Type_911', 'unknown')
        type_covid = row.get('Shock_Type_COVID', 'unknown')
        
        if type_911 == 'adiabatic' and type_covid == 'adiabatic':
            return 'Resilient'
        elif type_911 == 'non_adiabatic' or type_covid == 'non_adiabatic':
            if type_911 == 'non_adiabatic' and type_covid != 'non_adiabatic':
                return 'Hardened'  # Recovered from 9/11 trauma
            elif type_911 != 'non_adiabatic' and type_covid == 'non_adiabatic':
                return 'Vulnerable'  # COVID was worse for them
            else:
                return 'Transformed'  # Both shocks transformed them
        elif type_911 == 'uncertain' or type_covid == 'uncertain':
            return 'Uncertain'
        else:
            return 'Other'
    
    comparison['Taxonomy'] = comparison.apply(classify_taxonomy, axis=1)
    
    return comparison[['MSA_Code', 'MSA_Name_911', 'Shock_Type_911', 
                      'Shock_Type_COVID', 'Taxonomy']].rename(
        columns={'MSA_Name_911': 'MSA_Name'}
    )


def analyze_susceptibility_factors(df_911: pd.DataFrame, df_covid: pd.DataFrame) -> Dict:
    """
    Analyze which factors predict non-adiabatic responses.
    
    Parameters:
    -----------
    df_911 : pd.DataFrame
        Recession results
    df_covid : pd.DataFrame
        COVID results
        
    Returns:
    --------
    dict
        Factor analysis results
    """
    # Combine data
    df_911 = df_911.copy()
    df_911['Shock'] = 'Recession'
    df_covid = df_covid.copy()
    df_covid['Shock'] = 'COVID'
    
    combined = pd.concat([df_911, df_covid], ignore_index=True)
    
    # Binary outcome: non-adiabatic = 1, else = 0
    combined['non_adiabatic'] = (combined['Shock_Type'] == 'non_adiabatic').astype(int)
    
    factors = {}
    
    # Factor 1: Quench rate
    non_ad = combined[combined['non_adiabatic'] == 1]['Quench_Rate']
    ad = combined[combined['non_adiabatic'] == 0]['Quench_Rate']
    
    if len(non_ad) > 0 and len(ad) > 0:
        t_stat, p_val = stats.ttest_ind(non_ad.dropna(), ad.dropna())
        factors['quench_rate'] = {
            'non_adiabatic_mean': non_ad.mean(),
            'adiabatic_mean': ad.mean(),
            't_statistic': t_stat,
            'p_value': p_val
        }
    else:
        factors['quench_rate'] = {
            'note': 'No non-adiabatic cases detected for comparison'
        }
    
    # Factor 2: Variance ratio (if available)
    if 'Variance_Ratio' in combined.columns:
        non_ad = combined[combined['non_adiabatic'] == 1]['Variance_Ratio']
        ad = combined[combined['non_adiabatic'] == 0]['Variance_Ratio']
        
        if len(non_ad) > 0 and len(ad) > 0:
            t_stat, p_val = stats.ttest_ind(non_ad.dropna(), ad.dropna())
            factors['variance_ratio'] = {
                'non_adiabatic_mean': non_ad.mean(),
                'adiabatic_mean': ad.mean(),
                't_statistic': t_stat,
                'p_value': p_val
            }
    
    return factors


def visualize_comparison(df_911: pd.DataFrame, df_covid: pd.DataFrame, 
                        comparison: pd.DataFrame, output_dir: str = '../../output/shocks'):
    """Create comparison visualizations."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Figure 1: Side-by-side shock type comparison
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 9/11 classification
    if not df_911.empty:
        type_counts_911 = df_911['Shock_Type'].value_counts()
        colors = {'adiabatic': 'green', 'non_adiabatic': 'red', 'uncertain': 'gray', 'no_shock': 'blue'}
        type_counts_911.plot(kind='bar', ax=axes[0, 0], 
                            color=[colors.get(t, 'gray') for t in type_counts_911.index])
        axes[0, 0].set_title('9/11 Shock Classification', fontsize=12, fontweight='bold')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].tick_params(axis='x', rotation=45)
    
    # COVID classification
    if not df_covid.empty:
        type_counts_covid = df_covid['Shock_Type'].value_counts()
        type_counts_covid.plot(kind='bar', ax=axes[0, 1], 
                              color=[colors.get(t, 'gray') for t in type_counts_covid.index])
        axes[0, 1].set_title('COVID-19 Shock Classification', fontsize=12, fontweight='bold')
        axes[0, 1].set_ylabel('Count')
        axes[0, 1].tick_params(axis='x', rotation=45)
    
    # Comparison (stacked)
    if not comparison.empty:
        comp_pivot = comparison.groupby(['Shock_Type_911', 'Shock_Type_COVID']).size().unstack(fill_value=0)
        comp_pivot.plot(kind='bar', stacked=True, ax=axes[0, 2], 
                       color=[colors.get(t, 'gray') for t in comp_pivot.columns])
        axes[0, 2].set_title('Cross-Shock Comparison', fontsize=12, fontweight='bold')
        axes[0, 2].set_xlabel('9/11 Classification')
        axes[0, 2].set_ylabel('Count')
        axes[0, 2].legend(title='COVID Classification', bbox_to_anchor=(1.05, 1))
        axes[0, 2].tick_params(axis='x', rotation=45)
    
    # Quench rate comparison
    if not df_911.empty and not df_covid.empty:
        # Melt for seaborn
        quench_data = []
        for _, row in df_911.iterrows():
            quench_data.append({'Shock': '9/11', 'Quench_Rate': row['Quench_Rate']})
        for _, row in df_covid.iterrows():
            quench_data.append({'Shock': 'COVID', 'Quench_Rate': row['Quench_Rate']})
        
        quench_df = pd.DataFrame(quench_data)
        if HAS_SEABORN:
            sns.boxplot(data=quench_df, x='Shock', y='Quench_Rate', ax=axes[1, 0])
        else:
            # Fallback to matplotlib
            quench_pivot = quench_df.pivot(columns='Shock', values='Quench_Rate')
            quench_pivot.boxplot(ax=axes[1, 0])
        axes[1, 0].axhline(0.5, color='r', linestyle='--', alpha=0.7, label='Critical threshold')
        axes[1, 0].set_title('Quench Rate Distribution', fontsize=12, fontweight='bold')
        axes[1, 0].legend()
    
    # Recovery time comparison
    if not df_911.empty and not df_covid.empty:
        recovery_data = []
        for _, row in df_911.iterrows():
            rt = row['Recovery_Time_Years']
            if rt != 'N/A' and not pd.isna(rt):
                recovery_data.append({'Shock': '9/11', 'Recovery_Time': float(rt)})
        for _, row in df_covid.iterrows():
            rt = row['Recovery_Time_Years']
            if rt != 'N/A' and not pd.isna(rt):
                recovery_data.append({'Shock': 'COVID', 'Recovery_Time': float(rt)})
        
        if recovery_data:
            recovery_df = pd.DataFrame(recovery_data)
            if HAS_SEABORN:
                sns.violinplot(data=recovery_df, x='Shock', y='Recovery_Time', ax=axes[1, 1])
            else:
                recovery_pivot = recovery_df.pivot(columns='Shock', values='Recovery_Time')
                recovery_pivot.boxplot(ax=axes[1, 1])
            axes[1, 1].set_title('Recovery Time Distribution', fontsize=12, fontweight='bold')
            axes[1, 1].set_ylabel('Recovery Time (years)')
    
    # Bifurcation rate comparison
    if not df_911.empty and not df_covid.empty:
        bifurcation_data = {
            '9/11': [
                df_911['Bifurcation'].sum(),
                len(df_911) - df_911['Bifurcation'].sum()
            ],
            'COVID': [
                df_covid['Bifurcation'].sum(),
                len(df_covid) - df_covid['Bifurcation'].sum()
            ]
        }
        
        x = np.arange(len(bifurcation_data))
        width = 0.35
        
        axes[1, 2].bar(x - width/2, [bifurcation_data['9/11'][0], bifurcation_data['COVID'][0]], 
                      width, label='Bifurcation', color='red', alpha=0.7)
        axes[1, 2].bar(x + width/2, [bifurcation_data['9/11'][1], bifurcation_data['COVID'][1]], 
                      width, label='No Bifurcation', color='green', alpha=0.7)
        
        axes[1, 2].set_xticks(x)
        axes[1, 2].set_xticklabels(['9/11', 'COVID'])
        axes[1, 2].set_title('Bifurcation Detection', fontsize=12, fontweight='bold')
        axes[1, 2].legend()
        axes[1, 2].set_ylabel('Count')
    
    plt.suptitle('9/11 vs COVID-19: Shock Response Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/shock_comparison_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Figure 2: Taxonomy visualization
    if not comparison.empty and 'Taxonomy' in comparison.columns:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        taxonomy_counts = comparison['Taxonomy'].value_counts()
        colors_tax = {
            'Resilient': 'green',
            'Transformed': 'red',
            'Hardened': 'orange',
            'Vulnerable': 'purple',
            'Uncertain': 'gray',
            'Other': 'black'
        }
        
        taxonomy_counts.plot(kind='bar', ax=ax1, 
                            color=[colors_tax.get(t, 'gray') for t in taxonomy_counts.index])
        ax1.set_title('Urban Shock Response Taxonomy', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Taxonomy Category')
        ax1.set_ylabel('Count')
        ax1.tick_params(axis='x', rotation=45)
        
        # Transition matrix heatmap
        if 'Shock_Type_911' in comparison.columns and 'Shock_Type_COVID' in comparison.columns:
            transition = pd.crosstab(comparison['Shock_Type_911'], 
                                    comparison['Shock_Type_COVID'])
            if HAS_SEABORN:
                sns.heatmap(transition, annot=True, fmt='d', cmap='YlOrRd', ax=ax2)
            else:
                # Fallback: show as text table
                ax2.axis('off')
                table_text = transition.to_string()
                ax2.text(0.1, 0.5, table_text, fontsize=8, family='monospace',
                        verticalalignment='center')
            ax2.set_title('Shock Type Transition Matrix', fontsize=12, fontweight='bold')
            ax2.set_xlabel('COVID-19 Classification')
            ax2.set_ylabel('Great Recession Classification')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/shock_taxonomy.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    print(f"Comparison visualizations saved to {output_dir}")


def generate_report(df_911: pd.DataFrame, df_covid: pd.DataFrame, 
                   comparison: pd.DataFrame, stats_results: Dict,
                   output_dir: str = '../../output/shocks'):
    """Generate comprehensive comparison report."""
    
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("URBAN SHOCK COMPARISON REPORT: 9/11 vs COVID-19")
    report_lines.append("Dissipative Urbanism - Shock Analysis")
    report_lines.append("=" * 80)
    report_lines.append("")
    
    # Executive Summary
    report_lines.append("EXECUTIVE SUMMARY")
    report_lines.append("-" * 80)
    
    if not df_911.empty:
        report_lines.append(f"\nGreat Recession (2008) Analysis:")
        report_lines.append(f"  Total MSAs analyzed: {len(df_911)}")
        type_counts = df_911['Shock_Type'].value_counts()
        for shock_type, count in type_counts.items():
            pct = count / len(df_911) * 100
            report_lines.append(f"  {shock_type.capitalize()}: {count} ({pct:.1f}%)")
    
    if not df_covid.empty:
        report_lines.append(f"\nCOVID-19 Analysis:")
        report_lines.append(f"  Total MSAs analyzed: {len(df_covid)}")
        type_counts = df_covid['Shock_Type'].value_counts()
        for shock_type, count in type_counts.items():
            pct = count / len(df_covid) * 100
            report_lines.append(f"  {shock_type.capitalize()}: {count} ({pct:.1f}%)")
    
    # Statistical Comparison
    if stats_results:
        report_lines.append("\n" + "-" * 80)
        report_lines.append("STATISTICAL COMPARISON")
        report_lines.append("-" * 80)
        report_lines.append(f"\nChi-square test for independence:")
        report_lines.append(f"  χ² = {stats_results.get('chi2', 'N/A'):.4f}")
        report_lines.append(f"  p-value = {stats_results.get('p_value', 'N/A'):.4f}")
        report_lines.append(f"  Cramér's V (effect size) = {stats_results.get('cramers_v', 'N/A'):.4f}")
        
        if stats_results.get('p_value', 1) < 0.05:
            report_lines.append("  → Statistically significant difference in shock type distributions")
        else:
            report_lines.append("  → No statistically significant difference in shock type distributions")
    
    # Taxonomy
    if not comparison.empty and 'Taxonomy' in comparison.columns:
        report_lines.append("\n" + "-" * 80)
        report_lines.append("URBAN SHOCK RESPONSE TAXONOMY")
        report_lines.append("-" * 80)
        
        taxonomy_counts = comparison['Taxonomy'].value_counts()
        for category, count in taxonomy_counts.items():
            report_lines.append(f"\n{category}: {count} MSAs")
            
            msas_in_category = comparison[comparison['Taxonomy'] == category]['MSA_Name_911'].tolist()
            for msa in msas_in_category:
                report_lines.append(f"  - {msa}")
    
    # Key Findings
    report_lines.append("\n" + "=" * 80)
    report_lines.append("KEY FINDINGS")
    report_lines.append("=" * 80)
    
    if not comparison.empty:
        resilient = comparison[comparison['Taxonomy'] == 'Resilient']
        transformed = comparison[comparison['Taxonomy'] == 'Transformed']
        vulnerable = comparison[comparison['Taxonomy'] == 'Vulnerable']
        
        report_lines.append(f"\n1. RESILIENCE PATTERNS")
        report_lines.append(f"   - {len(resilient)} MSAs showed resilience to both shocks")
        report_lines.append(f"   - {len(transformed)} MSAs were transformed by both shocks")
        
        report_lines.append(f"\n2. SHOCK SEVERITY COMPARISON")
        if not df_911.empty and not df_covid.empty:
            mean_quench_911 = df_911['Quench_Rate'].mean()
            mean_quench_covid = df_covid['Quench_Rate'].mean()
            report_lines.append(f"   - Mean quench rate (9/11): {mean_quench_911:.4f}")
            report_lines.append(f"   - Mean quench rate (COVID): {mean_quench_covid:.4f}")
            if mean_quench_covid > mean_quench_911:
                report_lines.append(f"   → COVID-19 had higher average quench rates (more non-adiabatic)")
            else:
                report_lines.append(f"   → 9/11 had higher average quench rates")
        
        report_lines.append(f"\n3. BIFURCATION PATTERNS")
        if not df_911.empty and not df_covid.empty:
            bifurcation_911 = df_911['Bifurcation'].sum()
            bifurcation_covid = df_covid['Bifurcation'].sum()
            report_lines.append(f"   - Bifurcations detected (9/11): {bifurcation_911}/{len(df_911)}")
            report_lines.append(f"   - Bifurcations detected (COVID): {bifurcation_covid}/{len(df_covid)}")
    
    report_lines.append("\n" + "=" * 80)
    
    # Save report
    report_text = "\n".join(report_lines)
    print(report_text)
    
    with open(f'{output_dir}/shock_comparison_report.txt', 'w') as f:
        f.write(report_text)
    
    print(f"\nReport saved to {output_dir}/shock_comparison_report.txt")


def main():
    """Main comparison function."""
    print("=" * 80)
    print("SHOCK COMPARISON")
    print("Great Recession (2008) vs COVID-19 (2020)")
    print("Dissipative Urbanism - Comparative Analysis")
    print("=" * 80)
    
    # Load results
    print("\nLoading classification results...")
    df_911, df_covid = load_classification_results()
    
    if df_911.empty and df_covid.empty:
        print("Error: No classification results found. Run analysis scripts first.")
        return
    
    # Create comparison table
    print("\nCreating comparison table...")
    comparison = create_comparison_table(df_911, df_covid)
    
    if not comparison.empty:
        print("\n" + comparison.to_string(index=False))
        comparison.to_csv('../../output/shocks/shock_comparison_table.csv', index=False)
    
    # Statistical comparison
    print("\nPerforming statistical comparison...")
    stats_results = compare_shock_types(df_911, df_covid)
    
    if stats_results:
        print(f"\nChi-square: {stats_results['chi2']:.4f}")
        print(f"p-value: {stats_results['p_value']:.4f}")
        print(f"Cramér's V: {stats_results['cramers_v']:.4f}")
    
    # Create taxonomy
    print("\nCreating shock response taxonomy...")
    taxonomy = create_shock_taxonomy(comparison)
    
    if not taxonomy.empty:
        print("\n" + taxonomy.to_string(index=False))
        taxonomy.to_csv('../../output/shocks/shock_taxonomy.csv', index=False)
    
    # Susceptibility factors
    print("\nAnalyzing susceptibility factors...")
    factors = analyze_susceptibility_factors(df_911, df_covid)
    
    if factors:
        print("\nSusceptibility Factors:")
        for factor, stats_dict in factors.items():
            print(f"\n  {factor}:")
            if 'note' in stats_dict:
                print(f"    Note: {stats_dict['note']}")
            else:
                print(f"    Non-adiabatic mean: {stats_dict['non_adiabatic_mean']:.4f}")
                print(f"    Adiabatic mean: {stats_dict['adiabatic_mean']:.4f}")
                print(f"    p-value: {stats_dict['p_value']:.4f}")
    
    # Visualizations
    print("\nCreating visualizations...")
    visualize_comparison(df_911, df_covid, comparison)
    
    # Generate report
    generate_report(df_911, df_covid, comparison, stats_results)
    
    print("\n" + "=" * 80)
    print("Comparison analysis complete!")
    print("=" * 80)


if __name__ == '__main__':
    main()
