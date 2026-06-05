"""Shared figure style for ALL Paper 2 matplotlib figures (Figs 2-7).
Every figure script imports this so the rcParams block is byte-identical and every
figure is authored at the true document text width -> identical rendered point sizes.
(Figure 1 is the SVG schematic and is NOT a matplotlib figure; leave it alone.)
"""
TEXTWIDTH_IN = 6.267   # = 452.9679 pt / 72.27, the document \textwidth

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def apply_style():
    plt.rcParams.update({
        "font.family":     "serif",
        "font.serif":      ["DejaVu Serif"],   # CM-like serif to match the 11pt body
        "font.size":       10,    # base
        "axes.labelsize":  11,    # axis labels ~ body text (11pt doc)
        "axes.titlesize":  11,    # panel/figure titles
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi":      120,
        "savefig.dpi":     300,
        "axes.linewidth":  0.9,
        "lines.linewidth": 1.8,
        "lines.markersize": 6,
        "axes.grid":       True,
        "grid.alpha":      0.30,
        "grid.linewidth":  0.6,
    })
