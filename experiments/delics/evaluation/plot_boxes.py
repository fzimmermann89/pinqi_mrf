"""Render subject-level DELICS boxplots in the established thesis style."""

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cbook import boxplot_stats
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

METHODS = ('cg', 'pinqi')
LABELS = ('Subspace-CG + dictionary', 'PINQI MRF')
COLORS = ('#B7B7B7', '#567BB5')
METRICS = (('mae_ms', 'MAE (ms) ↓'), ('ssim', 'SSIM ↑'), ('hfen', 'HFEN ↓'))


def save(fig: Figure, output: Path) -> None:
    """Save editable vector text and a preview."""
    for ext in ('pdf', 'png'):
        fig.savefig(f'{output}.{ext}', dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)


def write_rows(path: Path, rows: Sequence[Mapping[str, str | float]]) -> None:
    """Export the values used in the figure."""
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def boxes(subjects: Sequence[Mapping[str, str | float]], output: Path) -> None:
    """Use the MRpro box style with one value per held-out subject."""
    fig, axes = plt.subplots(len(METRICS), 2, figsize=(8.2, 4.55))
    fig.subplots_adjust(left=0.18, right=0.94, bottom=0.09, top=0.92, wspace=0.28, hspace=0.62)
    for j, parameter in enumerate(('t1', 't2')):
        axes[0, j].set_title(('T₁', 'T₂')[j], fontsize=13, pad=13)
        for i, (metric, label) in enumerate(METRICS):
            ax = axes[i, j]
            vals = [
                np.array([float(r[metric]) for r in subjects if r['parameter'] == parameter and r['method'] == method])
                for method in METHODS
            ]
            stats = [boxplot_stats(v, whis=1.5)[0] for v in vals]
            lo = min(min(s['whislo'], s['mean']) for s in stats)
            hi = max(max(s['whishi'], s['mean']) for s in stats)
            pad = (hi - lo) * 0.12
            if metric == 'ssim':
                limits = (min(0.8, np.floor((lo - 0.007) * 20) / 20), 1)
            elif metric == 'mae_ms':
                base_max = 150 if parameter == 't1' else 50
                limits = (0, max(base_max, np.ceil((hi + 2) / 10) * 10))
            else:
                limits = (max(0, lo - pad), hi + pad)
            places = [0, 0.43]
            for pos, color, v, s in zip(places, COLORS, vals, stats, strict=True):
                ax.bxp(
                    [s],
                    positions=[pos],
                    widths=0.2,
                    vert=False,
                    patch_artist=True,
                    manage_ticks=False,
                    boxprops={'facecolor': color, 'edgecolor': '#686868', 'linewidth': 0.65},
                    medianprops={'color': '#444', 'linewidth': 0.8},
                    whiskerprops={'color': '#777', 'linewidth': 0.65},
                    capprops={'color': '#777', 'linewidth': 0.65},
                    flierprops={'marker': 'd', 'markerfacecolor': '#555', 'markeredgecolor': '#555', 'markersize': 2.5},
                )
                for upper, count in enumerate(((v < limits[0]).sum(), (v > limits[1]).sum())):
                    if count:
                        ax.plot(
                            limits[upper],
                            pos,
                            marker='>' if upper else '<',
                            color='#444',
                            markersize=3.5,
                            clip_on=False,
                        )
                        ax.annotate(
                            str(count),
                            (limits[upper], pos),
                            xytext=(7 if upper else -7, 0),
                            textcoords='offset points',
                            ha='left' if upper else 'right',
                            va='center',
                            fontsize=6.3,
                        )
                fmt = '.1f' if metric == 'mae_ms' else '.3f'
                ax.text(
                    v.mean(),
                    pos + 0.19,
                    f'{v.mean():{fmt}} ± {v.std(ddof=1):{fmt}}',
                    fontsize=7.3,
                    color='#202020',
                    ha='center',
                    va='center',
                )
            ax.set(xlim=limits, ylim=(0.75, -0.24), xlabel=label)
            ax.set_yticks(places, LABELS, fontsize=9)
            ax.tick_params(axis='y', length=0, pad=13, labelleft=j == 0)
            ax.tick_params(axis='x', length=0, labelsize=8.5, pad=5)
            if limits in ((0.8, 1), (0, 150), (0, 50)):
                ax.set_xticks(
                    np.linspace(
                        *limits, 4 if metric == 'mae_ms' and parameter == 't1' else 5 if metric == 'ssim' else 6
                    )
                )
            else:
                ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.grid(axis='x', color='#D7D7D7', linewidth=0.55)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_visible(False)
    save(fig, output)
