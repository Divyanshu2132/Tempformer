#!/usr/bin/env python
"""Figure 4: generated and MD ensembles of twelve fast-folding proteins on their slowest collective coordinates.

For each protein the first two time-lagged independent components (TIC 1, TIC 2) were fitted to the reference MD
trajectory and the generated conformations projected onto them. Each row of three panels shows the free-energy
surface of the MD trajectory at its simulation temperature, with the aggregate trajectory length in parentheses
(left), and the surfaces of Tempformer ensembles of 500,000 conformations generated at that temperature (middle)
and at 413 K (right). Crosses mark the AlphaFold template. The Jensen-Shannon divergence (JSD) between each
generated distribution and the MD one is printed above its panel.

The surfaces, the divergences and the projected template are read from data/figure_data/all_atom_tempformer/fast_folding/<protein>.npz,
written by prepare_fast_folding_tica.py from the reference trajectories and the 500,000-structure ensembles (both
far too large for this repository).

  python figure4_fast_folding_tica.py
  python figure4_fast_folding_tica.py --out figure4.pdf
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from figure_utils import DATA_ROOT, add_common_args, save, tight_box

# the reading order of the figure: six rows in the left block, six in the right
PROTEINS = [["Chignolin", "BBA", "Villin", "BBL", "Homeodomain", "a3D"],
            ["Trp-cage", "WW-Domain", "NTL9", "Protein_B", "Protein_G", "Lambda-repressor"]]
LABELS = {"a3D": "alpha3D", "Protein_B": "Protein B", "Protein_G": "Protein G",
          "Lambda-repressor": r"$\lambda$-repressor", "Trp-cage": "Trp-Cage", "WW-Domain": "WW-Domain"}
G_MAX = 8.0                              # kcal/mol, top of the colour scale
CMAP = "Spectral_r"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--proteins", nargs="+", help="override the twelve proteins (one block, in order)")
    return add_common_args(p, "figure4_fast_folding_tica.pdf").parse_args()


def draw_row(fig, grid, z, name):
    """One protein: MD, generated at the MD temperature, generated at the high temperature, and a colour bar."""
    extent = [z["edges_x"][0], z["edges_x"][-1], z["edges_y"][0], z["edges_y"][-1]]
    T_md, T_high = float(z["T_md"]), float(z["T_high"])
    panels = ((z["G_md"], f"MD {T_md:g} K\n({float(z['md_total_us']):g} " + r"$\mu$s)"),
              (z["G_gen_md_T"], f"Tempformer {T_md:g} K\nJSD = {float(z['jsd_md_T']):.2f}"),
              (z["G_gen_high_T"], f"Tempformer {T_high:g} K\nJSD = {float(z['jsd_high_T']):.2f}"))
    axes = []
    for k, (G, title) in enumerate(panels):
        ax = fig.add_subplot(grid[0, k], sharex=axes[0] if axes else None, sharey=axes[0] if axes else None)
        axes.append(ax)
        im = ax.imshow(np.ma.masked_invalid(G), origin="lower", extent=extent, cmap=CMAP, aspect="auto",
                       vmin=0, vmax=G_MAX, interpolation="nearest")
        ax.scatter(*z["ref_tic"][:2], marker="x", s=26, color="black", linewidths=1.1, zorder=4)
        ax.set_title(title, fontsize=7, linespacing=1.15)
        ax.tick_params(labelsize=6, width=0.6, length=2)
        if k:
            plt.setp(ax.get_yticklabels(), visible=False)
        for side in ax.spines.values():
            side.set_linewidth(0.6)
    cax = fig.add_subplot(grid[0, 3])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Free energy\n[kcal/mol]", fontsize=6, linespacing=1.1)
    cb.ax.tick_params(labelsize=6, width=0.6, length=2)
    cb.outline.set_linewidth(0.6)
    axes[0].text(-0.42, 0.5, LABELS.get(name, name), transform=axes[0].transAxes, rotation=90, ha="center",
                 va="center", fontsize=8.5, fontweight="bold")
    return axes


def axis_legend(fig, ax, renderer):
    """The TIC 1 / TIC 2 arrows that stand in for axis labels under a block."""
    x = ax.get_position().x0
    y = tight_box(ax, fig, renderer)[0, 1] - 0.016              # below the axes with its tick labels
    h = 0.018 * 11 / max(fig.get_size_inches()[1], 1)           # same visual length whatever the figure height
    fig.text(x - 0.010, y, "TIC 2", rotation=90, ha="center", va="bottom", fontsize=7)
    fig.text(x + 0.006, y - 0.4 * h, "TIC 1", ha="left", va="center", fontsize=7)
    fig.lines.extend([plt.Line2D([x, x], [y, y + h], color="black", lw=0.8, transform=fig.transFigure),
                      plt.Line2D([x, x + 0.022], [y, y], color="black", lw=0.8, transform=fig.transFigure)])


def build(data_root=DATA_ROOT, proteins=None):
    """Draw the figure and return it (the notebook calls this; main() saves what it returns)."""
    root = Path(data_root) / "all_atom_tempformer/fast_folding"
    blocks = [list(proteins)] if proteins else PROTEINS
    plt.rcParams.update({"pdf.fonttype": 42})
    rows = max(len(b) for b in blocks)
    fig = plt.figure(figsize=(7.2 * len(blocks) / 2 if len(blocks) > 1 else 3.9, 1.33 * rows))
    outer = fig.add_gridspec(1, len(blocks), wspace=0.3, left=0.07, right=0.98, top=0.95, bottom=0.05)
    first_axes = []
    for b, block in enumerate(blocks):
        inner = outer[0, b].subgridspec(len(block), 1, hspace=0.75)
        for r, name in enumerate(block):
            path = root / f"{name}.npz"
            if not path.exists():
                raise FileNotFoundError(f"{path} missing: run prepare_fast_folding_tica.py {name}")
            grid = inner[r].subgridspec(1, 4, width_ratios=[1, 1, 1, 0.055], wspace=0.26)
            axes = draw_row(fig, grid, np.load(path), name)
            if r == len(block) - 1:
                first_axes.append(axes[0])
    fig.canvas.draw()
    for ax in first_axes:
        axis_legend(fig, ax, fig.canvas.get_renderer())
    return fig


def main():
    args = parse_args()
    fig = build(args.data_root, args.proteins)
    save(fig, args.out, dpi=args.dpi)


if __name__ == "__main__":
    main()
