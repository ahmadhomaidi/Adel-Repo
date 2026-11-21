import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e', 'mathtext.fontset': 'stix',
                     'axes.titlesize': 9, 'axes.labelsize': 8.5, 'legend.fontsize': 7.5})
BLUE, ORANGE, AQUA, GRAY, INK, PURPLE, OLIVE = '#2a78d6', '#eb6834', '#1baf7a', '#8c8b86', '#0b0b0b', '#7a5cc7', '#b08d1a'
LIGHTBLUE = '#eaf2fc'
SEQ = LinearSegmentedColormap.from_list('seq', ['#f3f7fd', '#a9c8f0', BLUE, '#174a8a'])
DIV = LinearSegmentedColormap.from_list('div', [ORANGE, '#f7d9cc', '#ffffff', '#c9ddf5', BLUE])
GRID = dict(color='#e6e5e0', lw=.6)
def save(fig, n):
    fig.savefig(n, dpi=300, bbox_inches='tight'); plt.close(fig)
