"""
Dissipative Urbanism: Publication-Quality Style Configuration

Thesis-consistent styling for all visualization figures.
Follows IEEE/Academic figure standards for publication.
"""

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from pathlib import Path

# =============================================================================
# FIGURE DIMENSIONS (in inches)
# =============================================================================
# Standard academic figure sizes
FIGURE_SIZES = {
    'single_column': (3.5, 2.625),      # 3.5 inch width for single column
    'full_width': (7.0, 4.375),          # 7 inch width for full width
    'square': (4.0, 4.0),                # Square figure
    'wide': (7.0, 3.0),                  # Wide but short
    'tall': (3.5, 5.0),                  # Tall figure
}

# =============================================================================
# COLOR PALETTES
# =============================================================================

# Primary palette: Perceptually uniform viridis variant
VIRIDIS_COLORS = [
    '#440154', '#472878', '#3e4a89', '#31688e', 
    '#26868e', '#1f9e89', '#35b779', '#6ece58', '#b5de2b'
]

# Diverging palette for positive/negative values
DIVERGING_COLORS = {
    'negative': '#d62728',      # Red for negative/divergent
    'neutral': '#f7f7f7',       # White for neutral
    'positive': '#2ca02c',      # Green for positive/convergent
}

# Regime classification colors
REGIME_COLORS = {
    'static_disordered': '#d62728',      # Red
    'weakly_dissipative': '#ff7f0e',     # Orange
    'dissipative_structure': '#2ca02c',  # Green
    'highly_organized': '#1f77b4',       # Blue
    'equilibrium': '#9467bd',            # Purple
    'adiabatic': '#2ca02c',              # Green for adiabatic
    'non_adiabatic': '#d62728',          # Red for non-adiabatic
}

# Top 10 MSA color scheme (distinct but harmonious)
TOP_MSA_COLORS = [
    '#1f77b4',  # NYC - Blue
    '#ff7f0e',  # LA - Orange
    '#2ca02c',  # Chicago - Green
    '#d62728',  # Dallas - Red
    '#9467bd',  # Houston - Purple
    '#8c564b',  # DC - Brown
    '#e377c2',  # Philly - Pink
    '#7f7f7f',  # Miami - Gray
    '#bcbd22',  # Atlanta - Olive
    '#17becf',  # Boston - Cyan
]

# Grayscale for backgrounds/context
GRAYSCALE = ['#000000', '#333333', '#666666', '#999999', '#cccccc', '#eeeeee']

# =============================================================================
# FONTS
# =============================================================================

def setup_thesis_fonts():
    """
    Configure matplotlib to use LaTeX-style serif fonts.
    Optimized for publication-quality figures.
    """
    plt.rcParams.update({
        # Font settings
        'font.family': 'serif',
        'font.serif': ['Computer Modern', 'Latin Modern Roman', 'DejaVu Serif', 'Times New Roman'],
        'font.size': 9,
        'axes.labelsize': 9,
        'axes.titlesize': 10,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 8,
        'figure.titlesize': 11,
        
        # LaTeX integration
        'text.usetex': False,  # Set to True if LaTeX is installed
        'mathtext.fontset': 'cm',  # Computer Modern for math
        'mathtext.rm': 'serif',
        
        # Line and marker settings
        'lines.linewidth': 1.2,
        'lines.markersize': 4,
        'lines.markeredgewidth': 0.5,
        
        # Axes settings
        'axes.linewidth': 0.8,
        'axes.edgecolor': '#333333',
        'axes.labelcolor': '#333333',
        
        # Tick settings
        'xtick.major.width': 0.8,
        'xtick.minor.width': 0.4,
        'ytick.major.width': 0.8,
        'ytick.minor.width': 0.4,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        
        # Grid settings
        'grid.linewidth': 0.4,
        'grid.alpha': 0.3,
        
        # Legend settings
        'legend.frameon': True,
        'legend.framealpha': 0.9,
        'legend.edgecolor': '#cccccc',
        'legend.fancybox': False,
        
        # Figure settings
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.format': 'pdf',
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.02,
        
        # Color cycle
        'axes.prop_cycle': plt.cycler(color=VIRIDIS_COLORS),
    })


def get_gradient_cmap(name='viridis', n_colors=256):
    """Get a perceptually uniform colormap."""
    if name == 'viridis':
        return plt.cm.viridis
    elif name == 'plasma':
        return plt.cm.plasma
    elif name == 'inferno':
        return plt.cm.inferno
    elif name == 'magma':
        return plt.cm.magma
    elif name == 'cividis':
        return plt.cm.cividis
    else:
        return plt.cm.viridis


# =============================================================================
# EXPORT SETTINGS
# =============================================================================

def save_figure(fig, filename, output_dir, formats=None, dpi=300):
    """
    Save figure in multiple formats for publication.
    
    Parameters:
    -----------
    fig : matplotlib.figure.Figure
        Figure to save
    filename : str
        Base filename (without extension)
    output_dir : str or Path
        Directory to save figures
    formats : list, optional
        List of formats to save (default: ['pdf', 'png'])
    dpi : int
        DPI for raster formats
    """
    if formats is None:
        formats = ['pdf', 'png']
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    saved_paths = []
    for fmt in formats:
        filepath = output_dir / f"{filename}.{fmt}"
        fig.savefig(filepath, dpi=dpi, bbox_inches='tight', 
                   pad_inches=0.02, format=fmt)
        saved_paths.append(filepath)
        print(f"  Saved: {filepath}")
    
    return saved_paths


# =============================================================================
# ANNOTATION STYLES
# =============================================================================

ANNOTATION_STYLE = dict(
    fontsize=8,
    ha='center',
    va='center',
    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
              edgecolor='gray', alpha=0.9, linewidth=0.5)
)

ARROW_STYLE = dict(
    arrowstyle='->',
    connectionstyle='arc3,rad=0.1',
    color='#333333',
    lw=0.8
)

# =============================================================================
# SHADING AND HIGHLIGHTING
# =============================================================================

def highlight_period(ax, start, end, color='#ffeb3b', alpha=0.2, label=None):
    """Highlight a time period with shaded background."""
    ax.axvspan(start, end, alpha=alpha, color=color, label=label)


def add_recession_shading(ax, alpha=0.15):
    """Add recession period shading to time series plots."""
    # 2008 Financial Crisis
    highlight_period(ax, 2008, 2009, color='#d62728', alpha=alpha, label='2008 Crisis')
    # 2020 COVID
    highlight_period(ax, 2020, 2021, color='#9467bd', alpha=alpha, label='COVID-19')


def add_event_annotations(ax, events):
    """
    Add vertical lines for significant events.
    
    Parameters:
    -----------
    ax : matplotlib.axes.Axes
        Axes to annotate
    events : dict
        {year: label} dictionary of events
    """
    for year, label in events.items():
        ax.axvline(x=year, color='#666666', linestyle='--', linewidth=0.8, alpha=0.7)
        ax.text(year, ax.get_ylim()[1], label, rotation=90, 
               ha='right', va='top', fontsize=7, color='#666666')


# =============================================================================
# CUSTOM COLORMAPS
# =============================================================================

def create_diverging_cmap(low_color='#d62728', mid_color='white', high_color='#2ca02c'):
    """Create a diverging colormap."""
    colors = [low_color, mid_color, high_color]
    return LinearSegmentedColormap.from_list('diverging', colors)


def create_regime_cmap():
    """Create colormap for regime classification."""
    colors = [
        REGIME_COLORS['static_disordered'],
        REGIME_COLORS['weakly_dissipative'],
        REGIME_COLORS['dissipative_structure'],
        REGIME_COLORS['highly_organized'],
    ]
    return LinearSegmentedColormap.from_list('regimes', colors)


# =============================================================================
# LAYOUT HELPERS
# =============================================================================

def adjust_subplots(fig, wspace=0.3, hspace=0.3):
    """Adjust subplot spacing."""
    fig.subplots_adjust(wspace=wspace, hspace=hspace)


def add_panel_labels(axes, labels=None, x=-0.15, y=1.05, fontsize=10, fontweight='bold'):
    """
    Add panel labels (a, b, c, ...) to subplots.
    
    Parameters:
    -----------
    axes : list of matplotlib.axes.Axes
        List of axes to label
    labels : list of str, optional
        Custom labels. If None, uses 'a', 'b', 'c', ...
    x, y : float
        Position of labels in axes coordinates
    fontsize : int
        Font size for labels
    fontweight : str
        Font weight for labels
    """
    if labels is None:
        labels = [f'({chr(97 + i)})' for i in range(len(axes))]
    
    for ax, label in zip(axes, labels):
        ax.text(x, y, label, transform=ax.transAxes, 
               fontsize=fontsize, fontweight=fontweight, va='top', ha='right')


# =============================================================================
# THESIS-SPECIFIC CONSTANTS
# =============================================================================

# Key years for annotations
KEY_YEARS = {
    'start': 2006,
    'financial_crisis': 2008,
    'recovery_start': 2010,
    'pre_covid': 2019,
    'covid': 2020,
    'covid_recovery': 2021,
    'end': 2023,
}

# Major MSAs for highlighting
TOP_MSAS = [
    ('35620', 'New York'),
    ('31080', 'Los Angeles'),
    ('16980', 'Chicago'),
    ('19100', 'Dallas'),
    ('26420', 'Houston'),
    ('47900', 'Washington DC'),
    ('37980', 'Philadelphia'),
    ('33100', 'Miami'),
    ('12060', 'Atlanta'),
    ('14460', 'Boston'),
]

# Map MSA codes to short names
MSA_SHORT_NAMES = {
    '35620': 'NYC',
    '31080': 'LA',
    '16980': 'Chicago',
    '19100': 'Dallas',
    '26420': 'Houston',
    '47900': 'DC',
    '37980': 'Philly',
    '33100': 'Miami',
    '12060': 'Atlanta',
    '14460': 'Boston',
    '41860': 'San Francisco',
    '42660': 'Seattle',
    '12420': 'Austin',
    '19740': 'Denver',
    '29820': 'Las Vegas',
    '36740': 'Orlando',
    '38060': 'Phoenix',
    '40140': 'Riverside',
    '45300': 'Tampa',
}

# Initialize on import
setup_thesis_fonts()
