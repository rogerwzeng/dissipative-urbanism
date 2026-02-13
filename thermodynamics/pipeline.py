"""
Dissipative Urbanism: Data Processing Pipeline

High-level pipeline for processing census data and computing thermodynamic metrics
for the Harvard Master's thesis on "Dissipative Urbanism."

This pipeline orchestrates:
1. Data ingestion from census data files
2. Entropy production calculations for each MSA and year
3. Lyapunov functional analysis for stability assessment
4. Dissipative structure classification
5. Output generation (CSV files, summary statistics)

Expected Input Data (from Data Agent):
- MSA population time series (2000-2023): CSV with columns [year, msa_id, population]
- Migration flow matrices: CSV with columns [year, origin_msa, dest_msa, flow_count]
- MSA metadata: CSV with columns [msa_id, msa_name, longitude, latitude, ...]
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import json
import warnings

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
    )


class DissipativeUrbanismPipeline:
    """
    Pipeline for computing thermodynamic metrics on urban population data.
    
    This class manages the full workflow from raw census data to
    dissipative structure classifications.
    
    Attributes:
    -----------
    data_dir : Path
        Directory containing input data files
    output_dir : Path
        Directory for output files
    msas : List[str]
        List of MSA IDs to analyze
    years : List[int]
        List of years in analysis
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
            Years to analyze. Default: 2000-2023
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.years = years if years is not None else list(range(2000, 2024))
        
        # Data containers
        self.populations: Optional[pd.DataFrame] = None
        self.flows: Optional[pd.DataFrame] = None
        self.msa_metadata: Optional[pd.DataFrame] = None
        self.distance_matrix: Optional[np.ndarray] = None
        self.msa_list: List[str] = []
        
        # Results containers
        self.entropy_results: Optional[pd.DataFrame] = None
        self.lyapunov_results: Optional[pd.DataFrame] = None
        self.classification_results: Optional[pd.DataFrame] = None
        
    def load_data(
        self,
        populations_file: str = "msa_populations.csv",
        flows_file: str = "msa_flows.csv",
        metadata_file: str = "msa_metadata.csv"
    ) -> 'DissipativeUrbanismPipeline':
        """
        Load input data from CSV files.
        
        Parameters:
        -----------
        populations_file : str
            CSV file with population data
        flows_file : str
            CSV file with flow data
        metadata_file : str
            CSV file with MSA metadata
            
        Returns:
        --------
        self (for method chaining)
        """
        # Load populations
        pop_path = self.data_dir / populations_file
        if pop_path.exists():
            self.populations = pd.read_csv(pop_path)
            print(f"Loaded populations: {len(self.populations)} records")
            self.msa_list = sorted(self.populations['msa_id'].unique().tolist())
            print(f"Found {len(self.msa_list)} MSAs")
        else:
            warnings.warn(f"Population file not found: {pop_path}")
        
        # Load flows
        flow_path = self.data_dir / flows_file
        if flow_path.exists():
            self.flows = pd.read_csv(flow_path)
            print(f"Loaded flows: {len(self.flows)} records")
        else:
            warnings.warn(f"Flow file not found: {flow_path}")
        
        # Load metadata
        meta_path = self.data_dir / metadata_file
        if meta_path.exists():
            self.msa_metadata = pd.read_csv(meta_path)
            print(f"Loaded metadata: {len(self.msa_metadata)} MSAs")
            
            # Build distance matrix if coordinates available
            if 'longitude' in self.msa_metadata.columns and 'latitude' in self.msa_metadata.columns:
                self._build_distance_matrix()
        else:
            warnings.warn(f"Metadata file not found: {meta_path}")
        
        return self
    
    def _build_distance_matrix(self):
        """Build distance matrix from MSA coordinates."""
        # Sort metadata by msa_id for consistency
        meta = self.msa_metadata.sort_values('msa_id')
        
        coords = meta[['longitude', 'latitude']].values
        n = len(coords)
        
        # Euclidean distance (approximate for small areas)
        # For more accuracy, use haversine formula
        self.distance_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    self.distance_matrix[i, j] = np.sqrt(
                        np.sum((coords[i] - coords[j]) ** 2)
                    )
                else:
                    self.distance_matrix[i, j] = np.inf
        
        print(f"Built distance matrix: {self.distance_matrix.shape}")
    
    def compute_entropy_production_by_year(
        self,
        equilibrium_method: str = 'gravity'
    ) -> pd.DataFrame:
        """
        Compute entropy production for each year and MSA.
        
        Parameters:
        -----------
        equilibrium_method : str
            Method for computing equilibrium ('gravity', 'average', 'first_year')
            
        Returns:
        --------
        pd.DataFrame
            Entropy production by year and MSA
        """
        if self.populations is None or self.flows is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        results = []
        n_msas = len(self.msa_list)
        
        # Create MSA index mapping
        msa_to_idx = {msa: i for i, msa in enumerate(self.msa_list)}
        
        for year in self.years:
            # Get population for this year
            year_pops = self.populations[self.populations['year'] == year]
            pops = np.zeros(n_msas)
            for _, row in year_pops.iterrows():
                if row['msa_id'] in msa_to_idx:
                    pops[msa_to_idx[row['msa_id']]] = row['population']
            
            # Get flow matrix for this year
            year_flows = self.flows[self.flows['year'] == year]
            flow_matrix = np.zeros((n_msas, n_msas))
            for _, row in year_flows.iterrows():
                if row['origin_msa'] in msa_to_idx and row['dest_msa'] in msa_to_idx:
                    i = msa_to_idx[row['origin_msa']]
                    j = msa_to_idx[row['dest_msa']]
                    flow_matrix[i, j] = row['flow_count']
            
            # Compute equilibrium
            if equilibrium_method == 'gravity' and self.distance_matrix is not None:
                p_eq = equilibrium_gravity_model(self.distance_matrix, pops)
            elif equilibrium_method == 'average':
                # Will compute average across all years (simplified here)
                p_eq = None
            else:
                p_eq = None
            
            # Compute entropy production
            sigma, details = compute_entropy_production(
                flow_matrix, pops, equilibrium=p_eq, return_components=True
            )
            
            # Store results
            for i, msa in enumerate(self.msa_list):
                results.append({
                    'year': year,
                    'msa_id': msa,
                    'entropy_production': details['sigma_per_region'][i],
                    'population': pops[i],
                    'population_share': details['population_shares'][i],
                    'equilibrium_share': details['equilibrium_shares'][i] if p_eq is not None else np.nan,
                })
        
        self.entropy_results = pd.DataFrame(results)
        return self.entropy_results
    
    def compute_lyapunov_analysis(
        self,
        attractor_method: str = 'hp_filter'
    ) -> pd.DataFrame:
        """
        Compute Lyapunov functional and stability metrics for each MSA.
        
        Parameters:
        -----------
        attractor_method : str
            Method for attractor estimation ('hp_filter', 'trend', 'moving_average')
            
        Returns:
        --------
        pd.DataFrame
            Lyapunov analysis results
        """
        if self.populations is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        results = []
        
        for msa in self.msa_list:
            # Get time series for this MSA
            msa_data = self.populations[self.populations['msa_id'] == msa].sort_values('year')
            
            if len(msa_data) < 5:
                warnings.warn(f"Insufficient data for MSA {msa}, skipping")
                continue
            
            pops = msa_data['population'].values
            years = msa_data['year'].values
            
            # Compute stability metrics
            stability = compute_stability_metrics(pops, years, attractor_method)
            
            # Store results for each year
            for i, year in enumerate(years):
                results.append({
                    'year': year,
                    'msa_id': msa,
                    'lyapunov_L': stability['lyapunov_series'][i],
                    'dL_dt': stability['dL_dt'][i],
                    'population': pops[i],
                    'attractor': stability['attractor'][i],
                })
            
            # Store summary for this MSA
            # (This would be stored separately in a real implementation)
        
        self.lyapunov_results = pd.DataFrame(results)
        return self.lyapunov_results
    
    def classify_dissipative_structures(
        self,
        lyapunov_convergent_fraction: float = 0.6,
        eta_threshold: float = 10.0
    ) -> pd.DataFrame:
        """
        Classify each MSA as dissipative structure or not.
        
        Parameters:
        -----------
        lyapunov_convergent_fraction : float
            Required fraction of convergent periods
        eta_threshold : float
            Minimum η value for dissipative structure classification
            
        Returns:
        --------
        pd.DataFrame
            Classification results for each MSA
        """
        if self.entropy_results is None or self.lyapunov_results is None:
            raise ValueError("Run compute_entropy_production_by_year() and compute_lyapunov_analysis() first.")
        
        results = []
        
        for msa in self.msa_list:
            # Get entropy production series
            ep_data = self.entropy_results[self.entropy_results['msa_id'] == msa]
            sigma_series = ep_data['entropy_production'].values
            
            # Get Lyapunov data
            lyap_data = self.lyapunov_results[self.lyapunov_results['msa_id'] == msa]
            dL_series = lyap_data['dL_dt'].values
            
            if len(sigma_series) == 0 or len(dL_series) == 0:
                continue
            
            # Compute dynamic order ratio
            sigma_dynamic = np.mean(np.maximum(sigma_series, 0))
            
            # Estimate static entropy from population distribution
            pops = ep_data['population'].values
            pop_shares = pops / pops.sum() if pops.sum() > 0 else np.ones(len(pops)) / len(pops)
            S_static = -np.sum(pop_shares * np.log(pop_shares + 1e-10))
            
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
            
            results.append({
                'msa_id': msa,
                'is_dissipative_structure': criteria.is_dissipative_structure,
                'confidence': criteria.confidence_score,
                'regime': regime,
                'eta': criteria.dynamic_order_ratio,
                'entropy_positive': criteria.entropy_production_positive,
                'lyapunov_convergent': criteria.lyapunov_convergent,
                'mean_sigma': np.mean(sigma_series),
                'total_sigma': np.sum(sigma_series),
                'stability_ratio': np.mean(dL_series < 0),
            })
        
        self.classification_results = pd.DataFrame(results)
        return self.classification_results
    
    def save_results(self, prefix: str = "thermodynamic_") -> 'DissipativeUrbanismPipeline':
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
        if self.entropy_results is not None:
            path = self.output_dir / f"{prefix}entropy_production.csv"
            self.entropy_results.to_csv(path, index=False)
            print(f"Saved entropy production: {path}")
        
        if self.lyapunov_results is not None:
            path = self.output_dir / f"{prefix}lyapunov_analysis.csv"
            self.lyapunov_results.to_csv(path, index=False)
            print(f"Saved Lyapunov analysis: {path}")
        
        if self.classification_results is not None:
            path = self.output_dir / f"{prefix}classification.csv"
            self.classification_results.to_csv(path, index=False)
            print(f"Saved classification: {path}")
        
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
            'years_analyzed': self.years,
            'dissipative_structures': {},
            'regime_distribution': {},
            'entropy_statistics': {},
            'stability_statistics': {},
        }
        
        if self.classification_results is not None:
            df = self.classification_results
            
            # Dissipative structure counts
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
        
        # Save report
        report_path = self.output_dir / "summary_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        print(f"Saved summary report: {report_path}")
        
        return report


def run_full_pipeline(
    data_dir: Union[str, Path],
    output_dir: Union[str, Path],
    years: Optional[List[int]] = None
) -> DissipativeUrbanismPipeline:
    """
    Run the complete thermodynamic analysis pipeline.
    
    This is a convenience function that executes the full workflow:
    1. Load data
    2. Compute entropy production
    3. Compute Lyapunov analysis
    4. Classify dissipative structures
    5. Save results and generate report
    
    Parameters:
    -----------
    data_dir : str or Path
        Directory containing input data
    output_dir : str or Path
        Directory for output files
    years : list of int, optional
        Years to analyze
        
    Returns:
    --------
    DissipativeUrbanismPipeline
        Pipeline instance with all results
    """
    pipeline = DissipativeUrbanismPipeline(data_dir, output_dir, years)
    
    # Run pipeline
    pipeline.load_data()
    pipeline.compute_entropy_production_by_year(equilibrium_method='gravity')
    pipeline.compute_lyapunov_analysis(attractor_method='hp_filter')
    pipeline.classify_dissipative_structures()
    pipeline.save_results()
    pipeline.generate_summary_report()
    
    return pipeline


# Example usage for testing with synthetic data
def create_synthetic_dataset(output_dir: Union[str, Path], n_msas: int = 10):
    """
    Create synthetic dataset for pipeline testing.
    
    Parameters:
    -----------
    output_dir : str or Path
        Directory to save synthetic data
    n_msas : int
        Number of MSAs to generate
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    np.random.seed(42)
    years = list(range(2000, 2024))
    
    # Generate MSA metadata
    msa_ids = [f"MSA_{i:03d}" for i in range(n_msas)]
    msa_names = [f"Metro Area {i+1}" for i in range(n_msas)]
    coords = np.random.rand(n_msas, 2) * 50  # Random coordinates
    
    metadata = pd.DataFrame({
        'msa_id': msa_ids,
        'msa_name': msa_names,
        'longitude': coords[:, 0],
        'latitude': coords[:, 1],
    })
    metadata.to_csv(output_dir / "msa_metadata.csv", index=False)
    
    # Generate populations
    pop_records = []
    for i, msa in enumerate(msa_ids):
        base_pop = np.random.lognormal(12, 1)  # ~100k to ~1M
        growth_rate = np.random.normal(0.01, 0.01)
        for year in years:
            pop = base_pop * np.exp(growth_rate * (year - 2000))
            pop += np.random.normal(0, base_pop * 0.02)  # Noise
            pop_records.append({
                'year': year,
                'msa_id': msa,
                'population': max(int(pop), 1000)
            })
    
    populations = pd.DataFrame(pop_records)
    populations.to_csv(output_dir / "msa_populations.csv", index=False)
    
    # Generate flows
    flow_records = []
    for year in years:
        for i, origin in enumerate(msa_ids):
            for j, dest in enumerate(msa_ids):
                if i != j:
                    # Gravity-like flows
                    pop_i = populations[(populations['year'] == year) & 
                                       (populations['msa_id'] == origin)]['population'].values[0]
                    pop_j = populations[(populations['year'] == year) & 
                                       (populations['msa_id'] == dest)]['population'].values[0]
                    dist = np.sqrt(np.sum((coords[i] - coords[j])**2)) + 1
                    
                    flow = (pop_i * pop_j) / (dist ** 2) / 1000
                    flow *= np.random.lognormal(0, 0.3)
                    
                    flow_records.append({
                        'year': year,
                        'origin_msa': origin,
                        'dest_msa': dest,
                        'flow_count': int(flow)
                    })
    
    flows = pd.DataFrame(flow_records)
    flows.to_csv(output_dir / "msa_flows.csv", index=False)
    
    print(f"Created synthetic dataset in {output_dir}")
    print(f"  - {n_msas} MSAs")
    print(f"  - {len(years)} years ({min(years)}-{max(years)})")
    print(f"  - {len(populations)} population records")
    print(f"  - {len(flows)} flow records")
    
    return output_dir


if __name__ == "__main__":
    # Example: Run pipeline with synthetic data
    print("=" * 70)
    print("DISSIPATIVE URBANISM - PIPELINE DEMO")
    print("=" * 70)
    
    # Create synthetic data
    data_dir = Path("/tmp/dissipative_urbanism_data")
    output_dir = Path("/tmp/dissipative_urbanism_output")
    
    create_synthetic_dataset(data_dir, n_msas=5)
    
    # Run pipeline
    pipeline = run_full_pipeline(data_dir, output_dir)
    
    # Print summary
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"\nTotal MSAs analyzed: {len(pipeline.msa_list)}")
    print(f"Years: {min(pipeline.years)}-{max(pipeline.years)}")
    
    if pipeline.classification_results is not None:
        df = pipeline.classification_results
        n_dissipative = df['is_dissipative_structure'].sum()
        print(f"\nDissipative structures: {int(n_dissipative)}/{len(df)} ({100*n_dissipative/len(df):.1f}%)")
        print(f"Regime distribution:")
        for regime, count in df['regime'].value_counts().items():
            print(f"  - {regime}: {count}")
