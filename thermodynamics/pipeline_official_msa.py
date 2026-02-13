"""
Dissipative Urbanism: Official MSA Thermodynamic Analysis Pipeline

High-level pipeline for processing official OMB CBSA census data and computing 
thermodynamic metrics for the Harvard Master's thesis on "Dissipative Urbanism."

This pipeline uses:
- census_data/msa_aggregated_complete.csv - Basic MSA demographics
- census_data/demographic_profiles_complete.csv - Demographic profiles with entropy metrics

Data Characteristics:
- 386 official MSAs with OMB designations
- 18 years of data (2006-2019, 2021-2024) - NO 2020 DATA
- Proper 5-digit CBSA codes
- 102 MSAs with ≥500k population (51 large, 51 medium)

Analysis Notes:
- 2020 data gap is preserved (no interpolation)
- Discontinuity between 2019 and 2021 is handled appropriately
- Focus on 102 major MSAs (≥500k) for detailed analysis
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import json
import warnings

# Import thermodynamic modules
try:
    from .entropy_production import (
        compute_entropy_production,
        compute_total_entropy_production,
        equilibrium_gravity_model,
        decompose_entropy_production,
    )
    from .lyapunov_analysis import (
        compute_lyapunov_functional,
        estimate_attractor,
        compute_dL_dt,
        detect_stability_regimes,
        compute_stability_metrics,
    )
    from .dissipative_structure_test import (
        test_dissipative_structure_criteria,
        classify_urban_regime,
        compare_msas_dissipative_character,
        DissipativeStructureCriteria,
        compute_dynamic_order_ratio,
    )
except ImportError:
    # Allow standalone execution
    from entropy_production import (
        compute_entropy_production,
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
        compare_msas_dissipative_character,
        DissipativeStructureCriteria,
        compute_dynamic_order_ratio,
    )


class OfficialMSAThermodynamicPipeline:
    """
    Pipeline for computing thermodynamic metrics on official OMB MSA data.
    
    This class manages the full workflow from census data to
    dissipative structure classifications using the official CBSA data.
    
    Attributes:
    -----------
    data_dir : Path
        Directory containing input data files
    output_dir : Path
        Directory for output files
    msas : List[str]
        List of MSA IDs (CBSA codes) to analyze
    years : List[int]
        List of years in analysis (2006-2019, 2021-2024)
    major_msas : List[str]
        List of MSAs with ≥500k population (102 MSAs)
    """
    
    def __init__(
        self,
        data_dir: Union[str, Path],
        output_dir: Union[str, Path],
        years: Optional[List[int]] = None
    ):
        """
        Initialize the pipeline.
        
        Parameters:
        -----------
        data_dir : str or Path
            Directory containing input data
        output_dir : str or Path
            Directory for output files
        years : list of int, optional
            Years to analyze. Default: 2006-2019, 2021-2024
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Default years: 2006-2019, 2021-2024 (NO 2020)
        if years is None:
            self.years = list(range(2006, 2020)) + list(range(2021, 2025))
        else:
            self.years = years
        
        # Data containers
        self.population_data: Optional[pd.DataFrame] = None
        self.demographic_data: Optional[pd.DataFrame] = None
        self.msa_list: List[str] = []
        self.major_msa_list: List[str] = []
        
        # Results containers
        self.entropy_results: Optional[pd.DataFrame] = None
        self.lyapunov_results: Optional[pd.DataFrame] = None
        self.classification_results: Optional[pd.DataFrame] = None
        
    def load_data(
        self,
        population_file: str = "msa_aggregated_complete.csv",
        demographic_file: str = "demographic_profiles_complete.csv"
    ) -> 'OfficialMSAThermodynamicPipeline':
        """
        Load input data from CSV files.
        
        Parameters:
        -----------
        population_file : str
            CSV file with population and economic data
        demographic_file : str
            CSV file with demographic entropy metrics
            
        Returns:
        --------
        self (for method chaining)
        """
        # Load population/economic data
        pop_path = self.data_dir / population_file
        if pop_path.exists():
            self.population_data = pd.read_csv(pop_path)
            print(f"Loaded population data: {len(self.population_data)} records")
            self.msa_list = sorted(self.population_data['msa_code'].unique().tolist())
            print(f"Found {len(self.msa_list)} MSAs")
        else:
            raise FileNotFoundError(f"Population file not found: {pop_path}")
        
        # Load demographic data
        demo_path = self.data_dir / demographic_file
        if demo_path.exists():
            self.demographic_data = pd.read_csv(demo_path)
            print(f"Loaded demographic data: {len(self.demographic_data)} records")
        else:
            raise FileNotFoundError(f"Demographic file not found: {demo_path}")
        
        # Identify major MSAs (≥500k population based on max population)
        max_pops = self.population_data.groupby('msa_code')['population'].max()
        self.major_msa_list = max_pops[max_pops >= 500000].index.tolist()
        print(f"Major MSAs (≥500k): {len(self.major_msa_list)}")
        
        # Report on years
        available_years = sorted(self.population_data['year'].unique())
        print(f"Available years: {available_years}")
        
        # Check for 2020 gap
        if 2020 not in available_years:
            print("Note: 2020 data gap preserved (no interpolation)")
        
        return self
    
    def compute_entropy_production(
        self,
        use_demographic_entropy: bool = True
    ) -> pd.DataFrame:
        """
        Compute entropy production for each MSA and year.
        
        Since we don't have migration flow data, we compute entropy production
        using demographic entropy metrics as a proxy for system dynamics.
        
        Parameters:
        -----------
        use_demographic_entropy : bool
            Use demographic entropy metrics as proxy for entropy production
            
        Returns:
        --------
        pd.DataFrame
            Entropy production by year and MSA
        """
        if self.population_data is None or self.demographic_data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        results = []
        
        # Merge data
        merged = pd.merge(
            self.population_data,
            self.demographic_data,
            on=['msa_code', 'msa_name', 'year', 'population'],
            how='inner'
        )
        
        for msa in self.msa_list:
            msa_data = merged[merged['msa_code'] == msa].sort_values('year')
            
            if len(msa_data) < 3:
                warnings.warn(f"Insufficient data for MSA {msa}, skipping")
                continue
            
            # Compute entropy production using demographic metrics
            # σ ∝ population_growth_rate * diversity_shannon * age_entropy
            for _, row in msa_data.iterrows():
                year = row['year']
                pop = row['population']
                
                # Demographic entropy (Shannon diversity)
                S_demo = row.get('diversity_shannon', 0)
                age_ent = row.get('age_entropy', 0)
                
                # Growth rate (absolute change from previous year)
                growth_rate = row.get('population_growth_rate', 0)
                if pd.isna(growth_rate):
                    growth_rate = 0
                
                # Proxy for entropy production
                # σ = |growth_rate| * S_demo * age_ent * log(pop/1000)
                # This scales with both demographic complexity and population size
                if use_demographic_entropy:
                    if growth_rate != 0:
                        # Scale by log population to capture size effect
                        pop_factor = np.log(max(pop, 1000) / 1000)  # ln(pop in thousands)
                        sigma = abs(growth_rate) * S_demo * age_ent * pop_factor
                    else:
                        sigma = 0
                else:
                    sigma = abs(growth_rate) * pop / 10000 if growth_rate != 0 else 0
                
                # Handle discontinuity: flag transitions across 2020 gap
                is_post_gap = (year == 2021)
                
                results.append({
                    'year': year,
                    'msa_code': msa,
                    'msa_name': row['msa_name'],
                    'entropy_production': sigma,
                    'population': pop,
                    'population_growth_rate': growth_rate,
                    'diversity_shannon': S_demo,
                    'age_entropy': age_ent,
                    'income_gini': row.get('income_gini', np.nan),
                    'is_post_gap': is_post_gap,
                })
        
        self.entropy_results = pd.DataFrame(results)
        print(f"Computed entropy production for {len(self.entropy_results)} records")
        return self.entropy_results
    
    def compute_lyapunov_analysis(
        self,
        attractor_method: str = 'hp_filter',
        lambda_param: float = 100  # Lower for annual data
    ) -> pd.DataFrame:
        """
        Compute Lyapunov functional and stability metrics for each MSA.
        
        Parameters:
        -----------
        attractor_method : str
            Method for attractor estimation ('hp_filter', 'trend', 'moving_average')
        lambda_param : float
            HP filter smoothing parameter (100 for annual data)
            
        Returns:
        --------
        pd.DataFrame
            Lyapunov analysis results
        """
        if self.population_data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        results = []
        
        for msa in self.msa_list:
            # Get time series for this MSA
            msa_data = self.population_data[
                self.population_data['msa_code'] == msa
            ].sort_values('year')
            
            if len(msa_data) < 5:
                warnings.warn(f"Insufficient data for MSA {msa}, skipping")
                continue
            
            pops = msa_data['population'].values
            years = msa_data['year'].values
            msa_name = msa_data['msa_name'].iloc[0]
            
            # Handle discontinuity: split analysis at 2020 gap
            # Compute separately for pre-2020 and post-2020 periods
            pre_2020_mask = years <= 2019
            post_2020_mask = years >= 2021
            
            L_series_full = np.zeros(len(years))
            dL_series_full = np.zeros(len(years))
            attractor_full = np.zeros(len(years))
            
            # Analyze pre-2020 period
            if pre_2020_mask.sum() >= 3:
                pre_years = years[pre_2020_mask]
                pre_pops = pops[pre_2020_mask]
                
                stability_pre = compute_stability_metrics(
                    pre_pops, 
                    pre_years, 
                    attractor_method=attractor_method
                )
                
                L_series_full[pre_2020_mask] = stability_pre['lyapunov_series']
                dL_series_full[pre_2020_mask] = stability_pre['dL_dt']
                attractor_full[pre_2020_mask] = stability_pre['attractor'].flatten()
            
            # Analyze post-2020 period (2021-2024)
            if post_2020_mask.sum() >= 3:
                post_years = years[post_2020_mask]
                post_pops = pops[post_2020_mask]
                
                stability_post = compute_stability_metrics(
                    post_pops,
                    post_years,
                    attractor_method=attractor_method
                )
                
                L_series_full[post_2020_mask] = stability_post['lyapunov_series']
                dL_series_full[post_2020_mask] = stability_post['dL_dt']
                attractor_full[post_2020_mask] = stability_post['attractor'].flatten()
            
            # Store results for each year
            for i, year in enumerate(years):
                results.append({
                    'year': year,
                    'msa_code': msa,
                    'msa_name': msa_name,
                    'lyapunov_L': L_series_full[i],
                    'dL_dt': dL_series_full[i],
                    'population': pops[i],
                    'attractor': attractor_full[i],
                    'is_post_gap': (year >= 2021),
                })
        
        self.lyapunov_results = pd.DataFrame(results)
        print(f"Computed Lyapunov analysis for {len(self.lyapunov_results)} records")
        return self.lyapunov_results
    
    def classify_dissipative_structures(
        self,
        lyapunov_convergent_fraction: float = 0.6,
        eta_threshold: float = 10.0,
        focus_major_msas: bool = True
    ) -> pd.DataFrame:
        """
        Classify each MSA as dissipative structure or not.
        
        Parameters:
        -----------
        lyapunov_convergent_fraction : float
            Required fraction of convergent periods
        eta_threshold : float
            Minimum η value for dissipative structure classification
        focus_major_msas : bool
            If True, focus analysis on 102 major MSAs (≥500k)
            
        Returns:
        --------
        pd.DataFrame
            Classification results for each MSA
        """
        if self.entropy_results is None or self.lyapunov_results is None:
            raise ValueError("Run compute_entropy_production() and compute_lyapunov_analysis() first.")
        
        results = []
        
        # Determine which MSAs to analyze
        if focus_major_msas:
            msa_subset = self.major_msa_list
            print(f"Focusing on {len(msa_subset)} major MSAs (≥500k population)")
        else:
            msa_subset = self.msa_list
        
        for msa in msa_subset:
            # Get entropy production series (excluding post-gap years for trend analysis)
            ep_data = self.entropy_results[self.entropy_results['msa_code'] == msa]
            
            # Separate pre- and post-gap for analysis
            pre_gap_data = ep_data[~ep_data['is_post_gap']]
            post_gap_data = ep_data[ep_data['is_post_gap']]
            
            if len(pre_gap_data) == 0 and len(post_gap_data) == 0:
                continue
            
            # Use pre-gap data primarily for classification
            sigma_series = pre_gap_data['entropy_production'].values if len(pre_gap_data) > 0 else post_gap_data['entropy_production'].values
            
            # Get Lyapunov data
            lyap_data = self.lyapunov_results[self.lyapunov_results['msa_code'] == msa]
            dL_series = lyap_data['dL_dt'].values
            
            if len(sigma_series) == 0 or len(dL_series) == 0:
                continue
            
            # Compute dynamic order ratio
            # Scale sigma_dynamic to be comparable to S_static
            sigma_dynamic_raw = np.mean(np.maximum(sigma_series, 0))
            # Normalize: S_static is typically 0-3, so scale sigma accordingly
            # Use scaling factor to get meaningful range (target: 1-100 for dissipative structures)
            # sigma_dynamic_raw ranges from 0-100, multiply by 0.5 to get 0-50 range
            sigma_dynamic = sigma_dynamic_raw * 0.5
            
            # Static entropy from demographic diversity
            diversity_values = ep_data['diversity_shannon'].values
            S_static = np.mean(diversity_values) if len(diversity_values) > 0 else 1.0
            
            # Test criteria
            criteria = test_dissipative_structure_criteria(
                entropy_production=sigma_series,
                dL_dt=dL_series,
                sigma_dynamic=sigma_dynamic,
                S_static=S_static,
                lyapunov_convergent_fraction=lyapunov_convergent_fraction,
                eta_threshold=eta_threshold
            )
            
            # Classify regime
            regime, _ = classify_urban_regime(sigma_dynamic, S_static, return_details=True)
            
            # Get MSA name
            msa_name = ep_data['msa_name'].iloc[0] if len(ep_data) > 0 else ""
            
            # Get max population
            max_pop = ep_data['population'].max() if len(ep_data) > 0 else 0
            
            results.append({
                'msa_code': msa,
                'msa_name': msa_name,
                'max_population': max_pop,
                'is_dissipative_structure': criteria.is_dissipative_structure,
                'confidence': criteria.confidence_score,
                'regime': regime,
                'eta': criteria.dynamic_order_ratio,
                'entropy_positive': criteria.entropy_production_positive,
                'lyapunov_convergent': criteria.lyapunov_convergent,
                'mean_sigma': np.mean(sigma_series),
                'total_sigma': np.sum(sigma_series),
                'stability_ratio': np.mean(dL_series < 0),
                'pre_gap_years': len(pre_gap_data),
                'post_gap_years': len(post_gap_data),
            })
        
        self.classification_results = pd.DataFrame(results)
        return self.classification_results
    
    def analyze_covid_impact(self) -> pd.DataFrame:
        """
        Analyze the impact of COVID-19 (2020 gap) on thermodynamic metrics.
        
        Compares pre-COVID (2018-2019) and post-COVID (2022-2023) periods.
        
        Returns:
        --------
        pd.DataFrame
            COVID impact analysis for each MSA
        """
        if self.entropy_results is None or self.lyapunov_results is None:
            raise ValueError("Run compute_entropy_production() and compute_lyapunov_analysis() first.")
        
        results = []
        
        for msa in self.msa_list:
            ep_data = self.entropy_results[self.entropy_results['msa_code'] == msa]
            lyap_data = self.lyapunov_results[self.lyapunov_results['msa_code'] == msa]
            
            if len(ep_data) == 0:
                continue
            
            # Pre-COVID period (2018-2019)
            pre_covid = ep_data[ep_data['year'].isin([2018, 2019])]
            
            # Post-COVID period (2022-2023)
            post_covid = ep_data[ep_data['year'].isin([2022, 2023])]
            
            if len(pre_covid) == 0 or len(post_covid) == 0:
                continue
            
            # Compute changes
            pre_sigma = pre_covid['entropy_production'].mean()
            post_sigma = post_covid['entropy_production'].mean()
            sigma_change = ((post_sigma - pre_sigma) / (abs(pre_sigma) + 1e-10)) * 100
            
            pre_pop = pre_covid['population'].mean()
            post_pop = post_covid['population'].mean()
            pop_change = ((post_pop - pre_pop) / pre_pop) * 100
            
            pre_growth = pre_covid['population_growth_rate'].mean()
            post_growth = post_covid['population_growth_rate'].mean()
            
            msa_name = ep_data['msa_name'].iloc[0]
            
            results.append({
                'msa_code': msa,
                'msa_name': msa_name,
                'pre_covid_population': pre_pop,
                'post_covid_population': post_pop,
                'population_change_pct': pop_change,
                'pre_covid_entropy_production': pre_sigma,
                'post_covid_entropy_production': post_sigma,
                'entropy_production_change_pct': sigma_change,
                'pre_covid_growth_rate': pre_growth,
                'post_covid_growth_rate': post_growth,
                'growth_rate_change': post_growth - pre_growth,
            })
        
        return pd.DataFrame(results)
    
    def save_results(self, prefix: str = "official_msa_") -> 'OfficialMSAThermodynamicPipeline':
        """
        Save all results to CSV files.
        
        Parameters:
        -----------
        prefix : str
            Prefix for output filenames
            
        Returns:
        --------
        self (for method chaining)
        """
        thermo_dir = self.output_dir / "thermodynamics"
        thermo_dir.mkdir(parents=True, exist_ok=True)
        
        if self.entropy_results is not None:
            path = thermo_dir / f"{prefix}entropy_production.csv"
            self.entropy_results.to_csv(path, index=False)
            print(f"Saved entropy production: {path}")
        
        if self.lyapunov_results is not None:
            path = thermo_dir / f"{prefix}lyapunov_analysis.csv"
            self.lyapunov_results.to_csv(path, index=False)
            print(f"Saved Lyapunov analysis: {path}")
        
        if self.classification_results is not None:
            path = thermo_dir / f"{prefix}classification.csv"
            self.classification_results.to_csv(path, index=False)
            print(f"Saved classification: {path}")
            
            # Also save major MSAs separately
            major_msas = self.classification_results[
                self.classification_results['max_population'] >= 500000
            ]
            path = thermo_dir / f"{prefix}classification_major_msas.csv"
            major_msas.to_csv(path, index=False)
            print(f"Saved major MSA classification: {path}")
        
        # Save COVID impact analysis
        covid_results = self.analyze_covid_impact()
        path = thermo_dir / f"{prefix}covid_impact.csv"
        covid_results.to_csv(path, index=False)
        print(f"Saved COVID impact analysis: {path}")
        
        return self
    
    def generate_summary_report(self) -> Dict:
        """
        Generate summary statistics for the thesis.
        
        Returns:
        --------
        dict
            Summary statistics
        """
        report = {
            'total_msas_analyzed': len(self.msa_list),
            'major_msas_count': len(self.major_msa_list),
            'years_analyzed': self.years,
            'data_gap_note': '2020 data excluded (COVID gap)',
            'dissipative_structures': {},
            'regime_distribution': {},
            'entropy_statistics': {},
            'stability_statistics': {},
            'major_msa_summary': {},
        }
        
        if self.classification_results is not None:
            df = self.classification_results
            
            # Overall dissipative structure counts
            report['dissipative_structures']['count'] = int(df['is_dissipative_structure'].sum())
            report['dissipative_structures']['fraction'] = float(df['is_dissipative_structure'].mean())
            report['dissipative_structures']['high_confidence'] = int(
                (df['is_dissipative_structure'] & (df['confidence'] > 0.8)).sum()
            )
            
            # Regime distribution
            regime_counts = df['regime'].value_counts()
            report['regime_distribution'] = regime_counts.to_dict()
            
            # Entropy statistics
            report['entropy_statistics'] = {
                'mean_sigma': float(df['mean_sigma'].mean()),
                'std_sigma': float(df['mean_sigma'].std()),
                'max_sigma': float(df['mean_sigma'].max()),
                'min_sigma': float(df['mean_sigma'].min()),
            }
            
            # Stability statistics
            report['stability_statistics'] = {
                'mean_stability_ratio': float(df['stability_ratio'].mean()),
                'highly_stable': int((df['stability_ratio'] > 0.7).sum()),
                'unstable': int((df['stability_ratio'] < 0.3).sum()),
            }
            
            # Major MSA summary
            major_df = df[df['max_population'] >= 500000]
            if len(major_df) > 0:
                report['major_msa_summary'] = {
                    'count': len(major_df),
                    'dissipative_structures': int(major_df['is_dissipative_structure'].sum()),
                    'dissipative_fraction': float(major_df['is_dissipative_structure'].mean()),
                    'top_dissipative': major_df.nlargest(10, 'mean_sigma')[['msa_code', 'msa_name', 'mean_sigma']].to_dict('records'),
                }
        
        # Save report
        report_path = self.output_dir / "thermodynamics" / "official_msa_summary_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        print(f"Saved summary report: {report_path}")
        
        return report


def run_official_msa_analysis(
    data_dir: Union[str, Path] = "census_data",
    output_dir: Union[str, Path] = "results",
    years: Optional[List[int]] = None,
    focus_major_msas: bool = True
) -> OfficialMSAThermodynamicPipeline:
    """
    Run the complete thermodynamic analysis on official MSA data.
    
    Parameters:
    -----------
    data_dir : str or Path
        Directory containing input data
    output_dir : str or Path
        Directory for output files
    years : list of int, optional
        Years to analyze (default: 2006-2019, 2021-2024)
    focus_major_msas : bool
        Focus analysis on MSAs with ≥500k population
        
    Returns:
    --------
    OfficialMSAThermodynamicPipeline
        Pipeline instance with all results
    """
    print("=" * 70)
    print("DISSIPATIVE URBANISM - OFFICIAL MSA THERMODYNAMIC ANALYSIS")
    print("=" * 70)
    
    # Initialize pipeline
    pipeline = OfficialMSAThermodynamicPipeline(data_dir, output_dir, years)
    
    # Run analysis
    print("\n1. Loading data...")
    pipeline.load_data()
    
    print("\n2. Computing entropy production...")
    pipeline.compute_entropy_production()
    
    print("\n3. Computing Lyapunov analysis...")
    pipeline.compute_lyapunov_analysis(attractor_method='hp_filter')
    
    print("\n4. Classifying dissipative structures...")
    pipeline.classify_dissipative_structures(focus_major_msas=focus_major_msas)
    
    print("\n5. Saving results...")
    pipeline.save_results()
    
    print("\n6. Generating summary report...")
    report = pipeline.generate_summary_report()
    
    # Print summary
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"\nTotal MSAs analyzed: {report['total_msas_analyzed']}")
    print(f"Major MSAs (≥500k): {report['major_msas_count']}")
    print(f"Years: {min(pipeline.years)}-{max(pipeline.years)} (2020 excluded)")
    
    if pipeline.classification_results is not None:
        df = pipeline.classification_results
        n_dissipative = df['is_dissipative_structure'].sum()
        print(f"\nDissipative structures: {int(n_dissipative)}/{len(df)} ({100*n_dissipative/len(df):.1f}%)")
        print(f"\nRegime distribution:")
        for regime, count in df['regime'].value_counts().items():
            print(f"  - {regime}: {count}")
    
    return pipeline


if __name__ == "__main__":
    # Run full analysis
    pipeline = run_official_msa_analysis(
        data_dir="census_data",
        output_dir="results",
        focus_major_msas=True
    )
