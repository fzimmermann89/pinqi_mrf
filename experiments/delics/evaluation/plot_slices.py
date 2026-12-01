"""Render the thesis slice comparison from the held-out inference outputs."""

from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from cmap import Colormap


def plot_comparison(examples: list[tuple[dict, dict]], output: Path) -> None:
    """Plot reference maps, reconstructions, signed errors and scores."""
    maps = [maps for maps, _ in examples]
    height, width = np.minimum(
        np.max([np.ptp(np.argwhere(m['mask']), axis=0) + 7 for m in maps], axis=0),
        maps[0]['mask'].shape,
    )
    regions = []
    for m in maps:
        xy = np.argwhere(m['mask'])
        center = (xy.min(0) + xy.max(0) + 1) // 2
        y, x = np.clip(center - [height // 2, width // 2], 0, np.array(m['mask'].shape) - [height, width])
        regions.append(np.s_[y : y + height, x : x + width])

    bg = dict(bad='white')
    params = (
        ('t1', 'T₁', Colormap('crameri:lipari').to_matplotlib().with_extremes(**bg), 2.0, 0.3),
        ('t2', 'T₂', Colormap('crameri:navia').to_matplotlib().with_extremes(**bg), 0.2, 0.03),
    )
    error_cmap = matplotlib.colormaps['RdBu_r'].with_extremes(**bg)
    fig = plt.figure(figsize=(8.15, 7.75))
    blocks = fig.add_gridspec(1, 2, left=0.125, right=0.925, bottom=0.025, top=0.94, wspace=0.17)
    entries = (
        ('ref', False, 'Reference'),
        ('cg', False, 'Subspace-CG+\nDictionary'),
        ('cg', True, 'Error'),
        None,
        ('pinqi', False, 'PINQI MRF'),
        ('pinqi', True, 'Error'),
        None,
    )
    row_positions = (0, 2, 3, 4, 6, 7, 8)
    row_heights = (1, 0.10, 1, 1, 0.32, 0.13, 1, 1, 0.32)
    for side, (key, symbol, cmap, vmax, errmax) in enumerate(params):
        panel = blocks[0, side].subgridspec(
            len(row_heights),
            4,
            width_ratios=[1, 1, 1, 0.095],
            height_ratios=row_heights,
            wspace=0.045,
            hspace=0.034,
        )
        bbox = blocks[0, side].get_position(fig)
        fig.text((bbox.x0 + bbox.x1) / 2, 0.965, symbol, fontsize=15, fontweight='bold', ha='center')
        for row, entry in enumerate(entries):
            for col, ((m, scores), region) in enumerate(zip(examples, regions, strict=True)):
                ax = fig.add_subplot(panel[row_positions[row], col])
                ax.set_axis_off()
                if entry is None:
                    method = 'cg' if row == 3 else 'pinqi'
                    for i, label in enumerate(scores[key, method].splitlines()):
                        ax.text(
                            0.5, 1.18 - 0.30 * i, label, fontsize=7.5, ha='center', va='top', transform=ax.transAxes
                        )
                    continue

                method, error, label = entry
                values = m[f'{key}_{method}']
                if error:
                    values = values - m[f'{key}_ref']
                im = ax.imshow(
                    np.ma.array(values[region], mask=~m['mask'][region]),
                    cmap=error_cmap if error else cmap,
                    vmin=-errmax if error else 0,
                    vmax=errmax if error else vmax,
                    interpolation='nearest',
                )
                if method != 'ref':
                    ax.set_anchor('N' if error else 'S')
                if side == col == 0:
                    ax.text(
                        -0.14,
                        0.5,
                        label,
                        transform=ax.transAxes,
                        ha='right',
                        va='center',
                        fontsize=9.5,
                        fontweight='bold' if not error else 'normal',
                    )
            # Repeated reconstruction/error rows use the same scales.
            if entry is not None and row in (0, 2):
                error = entry[1]
                ticks = [-errmax, 0, errmax] if error else [0, vmax / 2, vmax]
                rect = panel[row_positions[row], 3].get_position(fig)
                cax = fig.add_axes([rect.x0, rect.y0, 0.6 * rect.width, rect.height])
                bar = fig.colorbar(im, cax=cax, ticks=ticks, extend='both' if error else 'max')
                bar.ax.tick_params(length=2.5, labelsize=8, pad=2)
                bar.ax.set_title('[s]', fontsize=8, pad=4, x=1)
                bar.outline.set_linewidth(0.45)
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ('pdf', 'png'):
        fig.savefig(f'{output}.{extension}', dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
