#!/usr/bin/env python3
"""
Dissipative Urbanism: Main Visualization Script

Run this script to generate all publication-quality figures for the thesis.

Usage:
    python run_visualization.py [--figures FIGURE_LIST] [--output-dir DIR]

Options:
    --figures, -f   Comma-separated list of figure numbers to generate (e.g., "1,3,5")
                    Default: all figures
    --output-dir, -o  Output directory for figures
                      Default: results/figures
    --format, -F    Output format(s): pdf, png, or both
                    Default: both

Examples:
    # Generate all figures
    python run_visualization.py

    # Generate only specific figures
    python run_visualization.py --figures 3,4,5

    # Save to custom directory
    python run_visualization.py --output-dir /path/to/figures
"""

import sys
import argparse
from pathlib import Path

# Add parent directory to path for imports
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root / 'src'))

from visualization.figure_generator import (
    generate_all_figures,
    generate_figure_1_conceptual,
    generate_figure_3_entropy_production,
    generate_figure_4_lyapunov,
    generate_figure_5_classification,
    generate_figure_6_manifold,
    generate_figure_7_geodesic,
    generate_figure_8_tearing,
    generate_figure_9_ews,
    generate_figure_10_taxonomy,
    generate_figure_11_comparison,
    generate_figure_12_resilience_map,
    generate_figure_13_process_comparison,
)
from visualization.style_config import setup_thesis_fonts


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Generate publication-quality figures for Dissipative Urbanism thesis',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Figure descriptions:
    1   Conceptual diagram of dissipative structure
    3   Entropy production time series (top 10 MSAs)
    4   Lyapunov stability analysis
    5   Dissipative structure classification
    6   Fisher metric evolution / manifold projection
    7   Geodesic deviation analysis
    8   Manifold tearing detection
    9   Critical slowing down indicators
    10  Shock taxonomy classification
    11  9/11 vs COVID comparison
    12  Integrated resilience map
    13  Process vs substantialist comparison
        """
    )
    
    parser.add_argument(
        '--figures', '-f',
        type=str,
        default='all',
        help='Comma-separated list of figure numbers to generate (default: all)'
    )
    
    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default=None,
        help='Output directory for figures (default: results/figures)'
    )
    
    parser.add_argument(
        '--format', '-F',
        type=str,
        choices=['pdf', 'png', 'both'],
        default='both',
        help='Output format (default: both)'
    )
    
    parser.add_argument(
        '--list', '-l',
        action='store_true',
        help='List all available figures and exit'
    )
    
    return parser.parse_args()


def list_figures():
    """Print list of available figures."""
    figures = {
        1: "Conceptual diagram of dissipative structure",
        3: "Entropy production time series (top 10 MSAs)",
        4: "Lyapunov stability analysis",
        5: "Dissipative structure classification",
        6: "Fisher metric evolution / manifold projection",
        7: "Geodesic deviation analysis",
        8: "Manifold tearing detection",
        9: "Critical slowing down indicators",
        10: "Shock taxonomy classification",
        11: "9/11 vs COVID comparison",
        12: "Integrated resilience map",
        13: "Process vs substantialist comparison",
    }
    
    print("\nAvailable figures:")
    print("-" * 60)
    for num, desc in sorted(figures.items()):
        print(f"  Figure {num:2d}: {desc}")
    print("-" * 60)
    print("\nNote: Figure 2 (Mathematical framework) is best created with LaTeX/TikZ")


def get_project_paths():
    """Get project directory paths."""
    # Assume script is in src/visualization/
    script_dir = Path(__file__).resolve().parent
    src_dir = script_dir.parent
    project_root = src_dir.parent
    
    return {
        'project_root': project_root,
        'src': src_dir,
        'visualization': script_dir,
        'data': project_root / 'results' / 'data',
        'output': project_root / 'output',
        'figures': project_root / 'results' / 'figures',
    }


def generate_figure(figure_num: int, paths: dict):
    """Generate a single figure by number."""
    figures_dir = paths['figures']
    data_dir = paths['data']
    output_dir = paths['output']
    
    # Map figure numbers to generator functions
    figure_map = {
        1: lambda: generate_figure_1_conceptual(figures_dir),
        3: lambda: generate_figure_3_entropy_production(data_dir, figures_dir),
        4: lambda: generate_figure_4_lyapunov(data_dir, figures_dir),
        5: lambda: generate_figure_5_classification(data_dir, figures_dir),
        6: lambda: generate_figure_6_manifold(data_dir, figures_dir),
        7: lambda: generate_figure_7_geodesic(data_dir, figures_dir),
        8: lambda: generate_figure_8_tearing(output_dir),
        9: lambda: generate_figure_9_ews(output_dir),
        10: lambda: generate_figure_10_taxonomy(output_dir),
        11: lambda: generate_figure_11_comparison(data_dir, output_dir),
        12: lambda: generate_figure_12_resilience_map(data_dir, output_dir),
        13: lambda: generate_figure_13_process_comparison(data_dir, output_dir),
    }
    
    if figure_num not in figure_map:
        print(f"Warning: Figure {figure_num} is not available (may require LaTeX)")
        return False
    
    try:
        print(f"\nGenerating Figure {figure_num}...")
        figure_map[figure_num]()
        print(f"  ✓ Figure {figure_num} generated successfully")
        return True
    except Exception as e:
        print(f"  ✗ Error generating Figure {figure_num}: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main entry point."""
    args = parse_args()
    
    # List figures if requested
    if args.list:
        list_figures()
        return
    
    # Setup fonts
    setup_thesis_fonts()
    
    # Get project paths
    paths = get_project_paths()
    
    # Override output directory if specified
    if args.output_dir:
        paths['figures'] = Path(args.output_dir)
    
    # Create output directory
    paths['figures'].mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("DISSIPATIVE URBANISM: THESIS FIGURE GENERATION")
    print("=" * 70)
    print(f"\nProject root: {paths['project_root']}")
    print(f"Data directory: {paths['data']}")
    print(f"Output directory: {paths['output']}")
    print(f"Figures directory: {paths['figures']}")
    
    # Determine which figures to generate
    if args.figures.lower() == 'all':
        print("\nGenerating ALL figures...")
        generate_all_figures(paths['data'], paths['output'], paths['figures'])
    else:
        try:
            figure_nums = [int(x.strip()) for x in args.figures.split(',')]
            print(f"\nGenerating selected figures: {figure_nums}")
            
            success_count = 0
            for num in figure_nums:
                if generate_figure(num, paths):
                    success_count += 1
            
            print(f"\n{success_count}/{len(figure_nums)} figures generated successfully")
        except ValueError:
            print("Error: Invalid figure list. Use comma-separated integers.")
            sys.exit(1)
    
    print("\n" + "=" * 70)
    print("FIGURE GENERATION COMPLETE")
    print("=" * 70)
    print(f"\nFigures saved to: {paths['figures']}")
    print("\nFiles generated:")
    for f in sorted(paths['figures'].glob('*.pdf')):
        print(f"  - {f.name}")
    for f in sorted(paths['figures'].glob('*.png')):
        print(f"  - {f.name}")


if __name__ == '__main__':
    main()
