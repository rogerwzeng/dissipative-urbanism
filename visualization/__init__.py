"""
Dissipative Urbanism Visualization Module

Publication-quality visualization tools for thesis figures.
"""

from .style_config import (
    setup_thesis_fonts,
    FIGURE_SIZES,
    TOP_MSA_COLORS,
    REGIME_COLORS,
    MSA_SHORT_NAMES,
    save_figure,
)

from .figure_generator import (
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
    generate_all_figures,
)

__all__ = [
    # Style
    'setup_thesis_fonts',
    'FIGURE_SIZES',
    'TOP_MSA_COLORS',
    'REGIME_COLORS',
    'MSA_SHORT_NAMES',
    'save_figure',
    # Figures
    'generate_figure_1_conceptual',
    'generate_figure_3_entropy_production',
    'generate_figure_4_lyapunov',
    'generate_figure_5_classification',
    'generate_figure_6_manifold',
    'generate_figure_7_geodesic',
    'generate_figure_8_tearing',
    'generate_figure_9_ews',
    'generate_figure_10_taxonomy',
    'generate_figure_11_comparison',
    'generate_figure_12_resilience_map',
    'generate_figure_13_process_comparison',
    'generate_all_figures',
]

__version__ = '1.0.0'
