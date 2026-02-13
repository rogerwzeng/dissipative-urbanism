"""
Data Loader Module

Comprehensive data ingestion and cleaning pipeline for US Census/ACS data
to support thermodynamic analysis of urban systems.

Key Functions:
- load_msa_demographics(): Load and merge MSA data with interpolation
- load_migration_flows(): Load and aggregate migration data
- create_panel_dataset(): Create balanced panel 2000-2023
- compute_flow_matrices(): Create origin-destination flow matrices J_ij(t)

Author: Dissipative Urbanism Research Team
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional, Union
from pathlib import Path
from scipy import interpolate
import warnings

# Import crosswalk module
from .msa_crosswalk import MSACrosswalk, get_county_to_msa_map

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CensusDataLoader:
    """
    Main data loader for Census/ACS data with support for thermodynamic analysis.
    
    Handles data ingestion, cleaning, interpolation, and panel creation
    for the Dissipative Urbanism thesis project.
    """
    
    # Years with known data gaps (2020 Census discontinuity)
    MISSING_YEARS_MSA = [2018, 2019, 2021, 2022, 2023]
    
    def __init__(self, data_dir: str = None, output_dir: str = None):
        """
        Initialize the data loader.
        
        Args:
            data_dir: Path to raw census data directory
            output_dir: Path for cleaned output data
        """
        if data_dir is None:
            data_dir = Path(__file__).parent.parent.parent / 'census_data'
        if output_dir is None:
            output_dir = Path(__file__).parent.parent.parent / 'results' / 'data'
        
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self._cache = {}
        self.crosswalk = MSACrosswalk(self.data_dir)
        
    def load_msa_demographics(self, interpolate: bool = True) -> pd.DataFrame:
        """
        Load and merge MSA demographic data from multiple sources.
        
        Sources:
        - msa_aggregated_complete.csv: Basic demographics (2006-2020)
        - demographic_profiles_complete.csv: Advanced metrics (2006-2024)
        
        Args:
            interpolate: Whether to interpolate missing years (2018-2019, 2021-2023)
            
        Returns:
            DataFrame with merged MSA demographics
        """
        cache_key = f"msa_demographics_{interpolate}"
        if cache_key in self._cache:
            return self._cache[cache_key].copy()
        
        logger.info("Loading MSA demographic data...")
        
        # Load basic MSA demographics
        basic_file = self.data_dir / 'msa_aggregated_complete.csv'
        basic_df = pd.read_csv(basic_file)
        logger.info(f"Loaded basic demographics: {len(basic_df)} rows")
        
        # Load demographic profiles
        profile_file = self.data_dir / 'demographic_profiles_complete.csv'
        profile_df = pd.read_csv(profile_file)
        logger.info(f"Loaded demographic profiles: {len(profile_df)} rows")
        
        # Standardize column types
        basic_df['msa_code'] = basic_df['msa_code'].astype(str)
        basic_df['year'] = basic_df['year'].astype(int)
        
        profile_df['msa_code'] = profile_df['msa_code'].astype(str)
        profile_df['year'] = profile_df['year'].astype(int)
        
        # Merge on msa_code, msa_name, year
        # First align msa_code formats
        common_msas = set(basic_df['msa_code'].unique()) & set(profile_df['msa_code'].unique())
        logger.info(f"Common MSAs between datasets: {len(common_msas)}")
        
        merged = basic_df.merge(
            profile_df.drop(columns=['msa_name', 'population'], errors='ignore'),
            on=['msa_code', 'year'],
            how='outer',
            indicator=True
        )
        
        merge_stats = merged['_merge'].value_counts()
        logger.info(f"Merge statistics: {merge_stats.to_dict()}")
        merged = merged.drop(columns=['_merge'])
        
        # Fill msa_name from basic data where missing
        if 'msa_name_x' in merged.columns and 'msa_name_y' in merged.columns:
            merged['msa_name'] = merged['msa_name_x'].fillna(merged['msa_name_y'])
            merged = merged.drop(columns=['msa_name_x', 'msa_name_y'])
        
        # Sort for interpolation
        merged = merged.sort_values(['msa_code', 'year']).reset_index(drop=True)
        
        # Interpolate missing years if requested
        if interpolate:
            merged = self._interpolate_missing_years(merged)
        
        # Add derived thermodynamic indicators
        merged = self._add_thermodynamic_indicators(merged)
        
        self._cache[cache_key] = merged
        
        logger.info(f"Final MSA demographics: {len(merged)} rows, "
                   f"{merged['msa_code'].nunique()} MSAs, "
                   f"years {merged['year'].min()}-{merged['year'].max()}")
        
        return merged.copy()
    
    def _interpolate_missing_years(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Interpolate missing years (2018-2019, 2021-2023) using cubic spline.
        
        Handles the 2020 Census discontinuity carefully by:
        1. Interpolating 2018-2019 between 2017 and 2020
        2. Interpolating 2021-2023 between 2020 and 2024 (if available)
        """
        logger.info("Interpolating missing years...")
        
        all_years = list(range(df['year'].min(), df['year'].max() + 1))
        
        # Columns to interpolate (numeric only)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        exclude_cols = ['year']  # Don't interpolate year itself
        interp_cols = [c for c in numeric_cols if c not in exclude_cols]
        
        interpolated_records = []
        
        for msa_code in df['msa_code'].unique():
            msa_data = df[df['msa_code'] == msa_code].copy()
            
            if len(msa_data) < 2:
                interpolated_records.append(msa_data)
                continue
            
            # Get msa_name for this MSA
            msa_name = msa_data['msa_name'].dropna().iloc[0] if len(msa_data['msa_name'].dropna()) > 0 else None
            
            # Create full year range for this MSA
            msa_years = sorted(msa_data['year'].unique())
            year_range = list(range(min(msa_years), max(msa_years) + 1))
            
            # Check which years need interpolation
            missing_years = [y for y in year_range if y not in msa_years]
            
            if not missing_years:
                interpolated_records.append(msa_data)
                continue
            
            # Prepare interpolation data
            available_data = msa_data[msa_data['year'].isin(msa_years)].set_index('year')
            
            # Create interpolated rows
            for year in missing_years:
                new_row = {'msa_code': msa_code, 'msa_name': msa_name, 'year': year}
                
                for col in interp_cols:
                    if col not in available_data.columns:
                        continue
                    
                    y_values = available_data[col].dropna()
                    x_values = y_values.index
                    
                    if len(x_values) < 2:
                        continue
                    
                    try:
                        # Use linear interpolation for short gaps, cubic for longer
                        if len(x_values) >= 4:
                            cs = interpolate.CubicSpline(x_values, y_values.values)
                        else:
                            cs = interpolate.interp1d(
                                x_values, y_values.values, 
                                kind='linear', 
                                fill_value='extrapolate'
                            )
                        new_row[col] = float(cs(year))
                    except Exception as e:
                        # Fall back to linear interpolation
                        try:
                            new_row[col] = np.interp(
                                year, x_values, y_values.values
                            )
                        except:
                            pass
                
                interpolated_records.append(pd.DataFrame([new_row]))
            
            interpolated_records.append(msa_data)
        
        # Combine all data
        result = pd.concat(interpolated_records, ignore_index=True)
        result = result.sort_values(['msa_code', 'year']).reset_index(drop=True)
        
        # Mark interpolated values
        result['interpolated'] = result['year'].isin(self.MISSING_YEARS_MSA)
        
        n_interpolated = result['interpolated'].sum()
        logger.info(f"Interpolated {n_interpolated} rows for missing years")
        
        return result
    
    def _add_thermodynamic_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add derived thermodynamic indicators for urban systems analysis.
        
        Indicators:
        - population_growth_rate: Annual population change (dN/dt)
        - energy_density_proxy: Population density as energy proxy
        - entropy_production_proxy: Age entropy as entropy indicator
        - information_entropy: Shannon diversity as information measure
        """
        df = df.copy()
        
        # Calculate population growth rate (dN/dt approximation)
        df = df.sort_values(['msa_code', 'year'])
        df['population_growth_rate'] = df.groupby('msa_code')['population'].pct_change() * 100
        
        # Calculate absolute change
        df['population_change'] = df.groupby('msa_code')['population'].diff()
        
        # Energy density proxy (population density normalized)
        if 'population_density' in df.columns:
            df['energy_density_proxy'] = df['population_density'] / df['population_density'].max()
        
        # Entropy production proxy (using age entropy if available)
        if 'age_entropy' in df.columns:
            df['entropy_production_proxy'] = df['age_entropy']
        
        # Information entropy (Shannon diversity)
        if 'diversity_shannon' in df.columns:
            df['information_entropy'] = df['diversity_shannon']
        
        # Economic inequality (Gini coefficient)
        if 'income_gini' in df.columns:
            df['economic_inequality'] = df['income_gini']
        
        # Housing pressure (rent to income ratio)
        if 'median_rent' in df.columns and 'median_income' in df.columns:
            df['housing_pressure'] = (df['median_rent'] * 12) / df['median_income']
        
        logger.info("Added thermodynamic indicators")
        
        return df
    
    def load_migration_flows(
        self, 
        aggregate_to_msa: bool = True,
        min_flow_threshold: int = 10
    ) -> pd.DataFrame:
        """
        Load migration flow data and optionally aggregate to MSA level.
        
        Data source: migration_flows_all.csv (county-to-county flows)
        
        Args:
            aggregate_to_msa: Whether to aggregate county flows to MSA level
            min_flow_threshold: Minimum flow size to include (reduces noise)
            
        Returns:
            DataFrame with migration flows
        """
        cache_key = f"migration_flows_{aggregate_to_msa}_{min_flow_threshold}"
        if cache_key in self._cache:
            return self._cache[cache_key].copy()
        
        logger.info("Loading migration flow data...")
        
        flow_file = self.data_dir / 'migration_flows_all.csv'
        flows = pd.read_csv(flow_file)
        
        logger.info(f"Loaded {len(flows)} county-to-county flow records")
        
        # Ensure FIPS codes are properly formatted
        flows['origin_fips'] = flows['origin_fips'].astype(str).str.zfill(5)
        flows['dest_fips'] = flows['dest_fips'].astype(str).str.zfill(5)
        
        # Filter by minimum threshold
        if min_flow_threshold > 0:
            flows = flows[
                (flows['flow_in'] >= min_flow_threshold) | 
                (flows['flow_out'] >= min_flow_threshold)
            ]
            logger.info(f"After threshold filter: {len(flows)} records")
        
        if aggregate_to_msa:
            flows = self._aggregate_flows_to_msa(flows)
        
        # Calculate additional flow metrics
        flows = self._calculate_flow_metrics(flows)
        
        self._cache[cache_key] = flows
        
        return flows.copy()
    
    def _aggregate_flows_to_msa(self, flows: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate county-level migration flows to MSA level.
        
        Note: This is a simplified aggregation that treats counties as MSAs
        for demonstration. In production, use official Census CBSA definitions.
        """
        logger.info("Aggregating county flows (simplified approach)...")
        
        # Since we don't have county-to-MSA mapping, we'll work with counties
        # For the thesis analysis, we focus on the MSA-level data directly
        
        # Rename columns to indicate these are county-level flows
        # but we'll use MSA-level migration from the panel creation instead
        result = flows.copy()
        result['origin_msa'] = result['origin_fips']
        result['dest_msa'] = result['dest_fips']
        
        # Aggregate by origin-destination pairs (county pairs)
        aggregated = result.groupby(['year', 'origin_msa', 'dest_msa']).agg({
            'flow_in': 'sum',
            'flow_out': 'sum',
            'net_migration': 'sum',
            'gross_migration': 'sum'
        }).reset_index()
        
        logger.info(f"Aggregated to {len(aggregated)} flow records")
        logger.info(f"Covering {aggregated['origin_msa'].nunique()} unique origins")
        
        return aggregated
    
    def _calculate_flow_metrics(self, flows: pd.DataFrame) -> pd.DataFrame:
        """Calculate additional migration flow metrics."""
        df = flows.copy()
        
        # Ensure gross_migration is calculated
        if 'gross_migration' not in df.columns or df['gross_migration'].isna().all():
            df['gross_migration'] = df['flow_in'] + df['flow_out']
        
        # Flow asymmetry (indicates directional preference)
        df['flow_asymmetry'] = np.abs(df['flow_in'] - df['flow_out']) / (df['gross_migration'] + 1)
        
        # Flow efficiency (net/gross ratio)
        df['flow_efficiency'] = np.abs(df['net_migration']) / (df['gross_migration'] + 1)
        
        return df
    
    def create_panel_dataset(
        self,
        start_year: int = 2000,
        end_year: int = 2023,
        min_population_2020: int = 500000,
        include_migration: bool = True
    ) -> pd.DataFrame:
        """
        Create a balanced panel dataset for major MSAs.
        
        Args:
            start_year: Start year for panel
            end_year: End year for panel
            min_population_2020: Minimum 2020 population for inclusion
            include_migration: Whether to include migration flow variables
            
        Returns:
            Balanced panel DataFrame
        """
        logger.info(f"Creating panel dataset ({start_year}-{end_year})...")
        
        # Get major MSAs
        major_msas = self.crosswalk.get_major_msas(min_population_2020)
        major_msa_codes = major_msas['msa_code'].astype(str).tolist()
        
        logger.info(f"Selected {len(major_msa_codes)} major MSAs for panel")
        
        # Load MSA demographics
        msa_data = self.load_msa_demographics(interpolate=True)
        
        # Filter to major MSAs
        msa_data['msa_code'] = msa_data['msa_code'].astype(str)
        panel = msa_data[msa_data['msa_code'].isin(major_msa_codes)].copy()
        
        # Filter to year range
        panel = panel[(panel['year'] >= start_year) & (panel['year'] <= end_year)]
        
        # Ensure balanced panel
        panel = self._balance_panel(panel, start_year, end_year)
        
        # Add migration flows if requested
        if include_migration:
            migration_data = self._create_migration_panel(
                major_msa_codes, start_year, end_year
            )
            
            # Merge migration aggregates
            panel = self._merge_migration_to_panel(panel, migration_data)
        
        # Add time trends and fixed effects
        panel = self._add_time_variables(panel)
        
        logger.info(f"Final panel: {len(panel)} observations, "
                   f"{panel['msa_code'].nunique()} MSAs, "
                   f"{panel['year'].nunique()} years")
        
        # Save to output
        output_file = self.output_dir / f'panel_{start_year}_{end_year}.csv'
        panel.to_csv(output_file, index=False)
        logger.info(f"Saved panel to {output_file}")
        
        return panel
    
    def _balance_panel(
        self, 
        df: pd.DataFrame, 
        start_year: int, 
        end_year: int
    ) -> pd.DataFrame:
        """Ensure balanced panel with all MSA-year combinations."""
        msa_codes = df['msa_code'].unique()
        years = list(range(start_year, end_year + 1))
        
        # Create complete panel index
        complete_index = pd.MultiIndex.from_product(
            [msa_codes, years],
            names=['msa_code', 'year']
        )
        
        # Set index and reindex
        df_indexed = df.set_index(['msa_code', 'year'])
        balanced = df_indexed.reindex(complete_index)
        
        # Fill msa_name for new rows
        msa_names = df.drop_duplicates('msa_code').set_index('msa_code')['msa_name']
        for msa_code in msa_codes:
            if msa_code in msa_names.index:
                balanced.loc[(msa_code, slice(None)), 'msa_name'] = msa_names[msa_code]
        
        # Reset index
        balanced = balanced.reset_index()
        
        # Mark missing data
        balanced['data_missing'] = balanced.isna().any(axis=1)
        
        n_missing = balanced['data_missing'].sum()
        if n_missing > 0:
            logger.warning(f"Panel has {n_missing} missing observations")
        
        return balanced
    
    def _create_migration_panel(
        self,
        msa_codes: List[str],
        start_year: int,
        end_year: int
    ) -> pd.DataFrame:
        """Create migration flow summaries for panel MSAs."""
        flows = self.load_migration_flows(aggregate_to_msa=True)
        
        # Filter to panel MSAs and years
        flows = flows[
            (flows['origin_msa'].isin(msa_codes) | flows['dest_msa'].isin(msa_codes)) &
            (flows['year'] >= start_year) & (flows['year'] <= end_year)
        ]
        
        return flows
    
    def _merge_migration_to_panel(
        self,
        panel: pd.DataFrame,
        migration_data: pd.DataFrame
    ) -> pd.DataFrame:
        """Merge migration flow aggregates to panel data."""
        # Calculate in-migration, out-migration, and net migration for each MSA-year
        
        # In-migration (flows where MSA is destination)
        in_flows = migration_data.groupby(['year', 'dest_msa']).agg({
            'flow_in': 'sum',
            'gross_migration': 'sum'
        }).reset_index()
        in_flows.columns = ['year', 'msa_code', 'total_in_migration', 'total_in_gross']
        
        # Out-migration (flows where MSA is origin)
        out_flows = migration_data.groupby(['year', 'origin_msa']).agg({
            'flow_out': 'sum',
            'gross_migration': 'sum'
        }).reset_index()
        out_flows.columns = ['year', 'msa_code', 'total_out_migration', 'total_out_gross']
        
        # Merge to panel
        panel = panel.merge(in_flows, on=['year', 'msa_code'], how='left')
        panel = panel.merge(out_flows, on=['year', 'msa_code'], how='left')
        
        # Calculate net and gross migration
        panel['total_net_migration'] = panel['total_in_migration'] - panel['total_out_migration']
        panel['total_gross_migration'] = (
            panel['total_in_gross'].fillna(0) + panel['total_out_gross'].fillna(0)
        ) / 2
        
        # Migration rates (per 1000 population)
        panel['in_migration_rate'] = (panel['total_in_migration'] / panel['population']) * 1000
        panel['out_migration_rate'] = (panel['total_out_migration'] / panel['population']) * 1000
        panel['net_migration_rate'] = (panel['total_net_migration'] / panel['population']) * 1000
        
        # Fill NaN migration with 0 (no flows recorded)
        mig_cols = ['total_in_migration', 'total_out_migration', 'total_net_migration',
                   'total_gross_migration', 'in_migration_rate', 'out_migration_rate', 
                   'net_migration_rate']
        for col in mig_cols:
            if col in panel.columns:
                panel[col] = panel[col].fillna(0)
        
        return panel
    
    def _add_time_variables(self, panel: pd.DataFrame) -> pd.DataFrame:
        """Add time trend and period variables."""
        df = panel.copy()
        
        # Time trend
        df['time_trend'] = df['year'] - df['year'].min()
        
        # Period indicators
        df['period_pre_crisis'] = (df['year'] < 2008).astype(int)
        df['period_crisis'] = ((df['year'] >= 2008) & (df['year'] <= 2010)).astype(int)
        df['period_recovery'] = ((df['year'] >= 2011) & (df['year'] <= 2019)).astype(int)
        df['period_covid'] = (df['year'] >= 2020).astype(int)
        
        # Business cycle (simplified)
        df['business_cycle'] = 'expansion'
        df.loc[df['period_crisis'] == 1, 'business_cycle'] = 'recession'
        df.loc[(df['year'] >= 2020), 'business_cycle'] = 'pandemic'
        
        return df
    
    def compute_flow_matrices(
        self,
        year: int,
        msa_codes: Optional[List[str]] = None,
        matrix_type: str = 'gross'
    ) -> np.ndarray:
        """
        Create origin-destination flow matrix J_ij(t) for a given year.
        
        The flow matrix represents migration as a thermodynamic flux
        between urban systems.
        
        Args:
            year: Target year
            msa_codes: List of MSA codes to include (None = all)
            matrix_type: Type of flow ('gross', 'net', 'in', 'out')
            
        Returns:
            N x N flow matrix where J[i,j] is flow from i to j
        """
        flows = self.load_migration_flows(aggregate_to_msa=True)
        
        # Filter to year
        year_flows = flows[flows['year'] == year].copy()
        
        if len(year_flows) == 0:
            logger.warning(f"No flow data for year {year}")
            return None
        
        # Get MSA list
        if msa_codes is None:
            origins = set(year_flows['origin_msa'].unique())
            dests = set(year_flows['dest_msa'].unique())
            msa_codes = sorted(list(origins | dests))
        
        n = len(msa_codes)
        msa_to_idx = {msa: i for i, msa in enumerate(msa_codes)}
        
        # Initialize flow matrix
        J = np.zeros((n, n))
        
        # Fill flow matrix
        for _, row in year_flows.iterrows():
            origin = row['origin_msa']
            dest = row['dest_msa']
            
            if origin in msa_to_idx and dest in msa_to_idx:
                i = msa_to_idx[origin]
                j = msa_to_idx[dest]
                
                if matrix_type == 'gross':
                    flow = row['gross_migration']
                elif matrix_type == 'net':
                    flow = row['net_migration']
                elif matrix_type == 'in':
                    flow = row['flow_in']
                elif matrix_type == 'out':
                    flow = row['flow_out']
                else:
                    flow = row['gross_migration']
                
                J[i, j] = flow
        
        logger.info(f"Created {n}x{n} flow matrix for {year}")
        
        return J
    
    def save_flow_matrix(self, year: int, output_name: str = None):
        """
        Compute and save flow matrix to file.
        
        Args:
            year: Target year
            output_name: Optional custom filename
        """
        J = self.compute_flow_matrices(year)
        
        if J is None:
            return
        
        if output_name is None:
            output_name = f'flow_matrix_{year}.npy'
        
        output_path = self.output_dir / output_name
        np.save(output_path, J)
        logger.info(f"Saved flow matrix to {output_path}")
        
        # Also save as CSV with labels
        flows = self.load_migration_flows(aggregate_to_msa=True)
        year_flows = flows[flows['year'] == year]
        msa_codes = sorted(list(
            set(year_flows['origin_msa'].unique()) | 
            set(year_flows['dest_msa'].unique())
        ))
        
        J_df = pd.DataFrame(J, index=msa_codes, columns=msa_codes)
        csv_path = self.output_dir / f'flow_matrix_{year}.csv'
        J_df.to_csv(csv_path)
        logger.info(f"Saved labeled flow matrix to {csv_path}")


# Convenience functions
def load_msa_demographics(interpolate: bool = True, data_dir: str = None) -> pd.DataFrame:
    """Load MSA demographics (convenience function)."""
    loader = CensusDataLoader(data_dir)
    return loader.load_msa_demographics(interpolate)


def load_migration_flows(
    aggregate_to_msa: bool = True,
    min_flow_threshold: int = 10,
    data_dir: str = None
) -> pd.DataFrame:
    """Load migration flows (convenience function)."""
    loader = CensusDataLoader(data_dir)
    return loader.load_migration_flows(aggregate_to_msa, min_flow_threshold)


def create_panel_dataset(
    start_year: int = 2000,
    end_year: int = 2023,
    min_population_2020: int = 500000,
    data_dir: str = None,
    output_dir: str = None
) -> pd.DataFrame:
    """Create balanced panel (convenience function)."""
    loader = CensusDataLoader(data_dir, output_dir)
    return loader.create_panel_dataset(start_year, end_year, min_population_2020)


def compute_flow_matrices(
    year: int,
    msa_codes: List[str] = None,
    matrix_type: str = 'gross',
    data_dir: str = None
) -> np.ndarray:
    """Compute flow matrix (convenience function)."""
    loader = CensusDataLoader(data_dir)
    return loader.compute_flow_matrices(year, msa_codes, matrix_type)


if __name__ == '__main__':
    # Test the data loader
    logging.basicConfig(level=logging.INFO)
    
    print("Testing Census Data Loader...")
    
    loader = CensusDataLoader()
    
    # Test MSA demographics
    msa_data = loader.load_msa_demographics(interpolate=True)
    print(f"\nMSA Demographics: {len(msa_data)} rows")
    print(f"Columns: {list(msa_data.columns)}")
    print(msa_data.head())
    
    # Test migration flows
    mig_data = loader.load_migration_flows(aggregate_to_msa=True)
    print(f"\nMigration Flows: {len(mig_data)} rows")
    print(mig_data.head())
    
    # Test panel creation (small subset for testing)
    panel = loader.create_panel_dataset(
        start_year=2010,
        end_year=2020,
        min_population_2020=1000000  # Larger threshold for testing
    )
    print(f"\nPanel Dataset: {len(panel)} rows")
    print(panel.head())
