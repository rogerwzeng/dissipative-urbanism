#!/usr/bin/env python3
"""
Complete Data Pipeline Runner

Runs the full data ingestion and cleaning pipeline for the
"Dissipative Urbanism: Non-Equilibrium Thermodynamics in American Metropolitan Areas"
thesis project.

Usage:
    python run_pipeline.py [--full] [--panel-only]

Options:
    --full       Run full pipeline including all outputs
    --panel-only Only create the balanced panel dataset
"""

import argparse
import logging
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from data_loader import CensusDataLoader
from uncertainty_quantification import CensusUncertaintyQuantifier

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_full_pipeline(
    data_dir: str = None,
    output_dir: str = None,
    start_year: int = 2006,
    end_year: int = 2023,
    min_population: int = 500000
):
    """
    Run the complete data pipeline.
    
    Args:
        data_dir: Path to raw Census data
        output_dir: Path for cleaned outputs
        start_year: Start year for panel
        end_year: End year for panel
        min_population: Minimum 2020 population for MSA inclusion
    """
    logger.info("=" * 60)
    logger.info("STARTING DISSIPATIVE URBANISM DATA PIPELINE")
    logger.info("=" * 60)
    
    # Initialize loader
    loader = CensusDataLoader(data_dir, output_dir)
    output_path = Path(loader.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Load and merge MSA demographics
    logger.info("\n[Step 1] Loading and merging MSA demographics...")
    msa_data = loader.load_msa_demographics(interpolate=True)
    
    # Add uncertainty bounds
    quantifier = CensusUncertaintyQuantifier()
    msa_data = quantifier.add_uncertainty_bounds(msa_data, 'population')
    
    # Save
    msa_file = output_path / 'msa_demographics_full.csv'
    msa_data.to_csv(msa_file, index=False)
    logger.info(f"  Saved: {msa_file}")
    
    # Step 2: Create balanced panel
    logger.info("\n[Step 2] Creating balanced panel dataset...")
    panel = loader.create_panel_dataset(
        start_year=start_year,
        end_year=end_year,
        min_population_2020=min_population,
        include_migration=True
    )
    
    # Add uncertainty to panel
    panel = quantifier.add_uncertainty_bounds(panel, 'population')
    if 'total_net_migration' in panel.columns:
        panel = quantifier.add_uncertainty_bounds(panel, 'total_net_migration')
    
    # Save
    panel_file = output_path / f'panel_{start_year}_{end_year}_major_msas.csv'
    panel.to_csv(panel_file, index=False)
    logger.info(f"  Saved: {panel_file}")
    
    # Step 3: Compute flow matrices for each year
    logger.info("\n[Step 3] Computing flow matrices...")
    flow_years = sorted(panel['year'].unique())
    
    for year in flow_years:
        try:
            loader.save_flow_matrix(year)
        except Exception as e:
            logger.warning(f"  Could not create flow matrix for {year}: {e}")
    
    # Step 4: Generate summary statistics
    logger.info("\n[Step 4] Generating summary statistics...")
    generate_summary_stats(msa_data, panel, output_path)
    
    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)
    
    # Print summary
    print_summary(msa_data, panel, start_year, end_year, min_population)


def generate_summary_stats(msa_data: 'pd.DataFrame', panel: 'pd.DataFrame', output_path: Path):
    """Generate summary statistics file."""
    import pandas as pd
    
    stats = {
        'msa_demographics': {
            'total_observations': len(msa_data),
            'unique_msas': msa_data['msa_code'].nunique(),
            'year_range': f"{msa_data['year'].min()}-{msa_data['year'].max()}",
            'interpolated_observations': int(msa_data['interpolated'].sum()) if 'interpolated' in msa_data.columns else 0,
        },
        'panel_dataset': {
            'total_observations': len(panel),
            'unique_msas': panel['msa_code'].nunique(),
            'year_range': f"{panel['year'].min()}-{panel['year'].max()}",
            'time_span_years': panel['year'].max() - panel['year'].min() + 1,
        }
    }
    
    # Write to file
    stats_file = output_path / 'pipeline_summary.txt'
    with open(stats_file, 'w') as f:
        f.write("DISSIPATIVE URBANISM DATA PIPELINE SUMMARY\n")
        f.write("=" * 50 + "\n\n")
        
        for section, values in stats.items():
            f.write(f"{section.upper()}:\n")
            for key, value in values.items():
                f.write(f"  {key}: {value}\n")
            f.write("\n")
    
    logger.info(f"  Saved summary: {stats_file}")


def print_summary(msa_data, panel, start_year, end_year, min_population):
    """Print pipeline summary to console."""
    print("\n" + "=" * 60)
    print("PIPELINE OUTPUT SUMMARY")
    print("=" * 60)
    
    print(f"\nMSA Demographics:")
    print(f"  - Total observations: {len(msa_data):,}")
    print(f"  - Unique MSAs: {msa_data['msa_code'].nunique()}")
    print(f"  - Year range: {msa_data['year'].min()}-{msa_data['year'].max()}")
    
    if 'interpolated' in msa_data.columns:
        n_interp = msa_data['interpolated'].sum()
        print(f"  - Interpolated observations: {n_interp:,} ({100*n_interp/len(msa_data):.1f}%)")
    
    print(f"\nPanel Dataset (pop >= {min_population:,} in 2020):")
    print(f"  - Observations: {len(panel):,}")
    print(f"  - MSAs included: {panel['msa_code'].nunique()}")
    print(f"  - Time span: {panel['year'].max() - panel['year'].min() + 1} years ({start_year}-{end_year})")
    
    # Show sample MSAs
    print(f"\nSample MSAs in panel:")
    sample_msas = panel[panel['year'] == 2020].nlargest(5, 'population')[['msa_name', 'population']]
    for _, row in sample_msas.iterrows():
        print(f"  - {row['msa_name']}: {row['population']:,.0f}")
    
    # Show thermodynamic indicators
    thermo_cols = [c for c in panel.columns if any(x in c.lower() for x in [
        'entropy', 'energy', 'information', 'growth', 'gini', 'diversity'
    ])]
    print(f"\nThermodynamic indicators available:")
    for col in thermo_cols[:5]:
        print(f"  - {col}")
    
    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='Run Dissipative Urbanism data pipeline'
    )
    parser.add_argument(
        '--full', 
        action='store_true',
        help='Run full pipeline with all outputs'
    )
    parser.add_argument(
        '--panel-only',
        action='store_true',
        help='Only create panel dataset'
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default=None,
        help='Path to raw data directory'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Path to output directory'
    )
    parser.add_argument(
        '--start-year',
        type=int,
        default=2006,
        help='Start year for panel'
    )
    parser.add_argument(
        '--end-year',
        type=int,
        default=2023,
        help='End year for panel'
    )
    parser.add_argument(
        '--min-population',
        type=int,
        default=500000,
        help='Minimum 2020 population for MSA inclusion'
    )
    
    args = parser.parse_args()
    
    if args.panel_only:
        # Quick panel creation only
        loader = CensusDataLoader(args.data_dir, args.output_dir)
        panel = loader.create_panel_dataset(
            args.start_year,
            args.end_year,
            args.min_population,
            include_migration=True
        )
        print(f"Created panel: {len(panel)} observations")
    else:
        # Full pipeline
        run_full_pipeline(
            args.data_dir,
            args.output_dir,
            args.start_year,
            args.end_year,
            args.min_population
        )


if __name__ == '__main__':
    main()
