#!/usr/bin/env python
"""Figure 2: residue fluctuations and conformational spread of generated and MD ensembles.

  A  Spearman correlation between the generated and mdCATH per-residue RMSF profiles of the 250 test domains at
     the five training temperatures, for Tempformer conditioned on AlphaFold2, DCA or ESM-2 features and for an
     anisotropic network model of the static structure
     (mdcath_test250/rmsf_spearman.csv, written by evaluation/evaluate.py and the ANM baseline).
  B-F  One test domain (1jj2J00 by default), 1,000 generated conformations per temperature:
  B  RMSF profiles, generated against MD;
  C  conformations projected on the first two principal components of the MD;
  D  densities of the backbone dihedral angles;
  E  distributions of the Ca RMSD of the generated conformations from the starting structure;
  F  left empty for the overlaid backbone renders (--structures to fill it).

The MD reference is the reduced mdCATH file written by prepare_mdcath_reference.py; the generated ensembles are
the 1,000-structure ones under mdcath_test250_1000samples/.

  python figure2_rmsf_ensembles.py
  python figure2_rmsf_ensembles.py --domain 1jj2J00 --out figure2.pdf
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import mdtraj as md
import numpy as np
import pandas as pd
import seaborn as sns

from figure_utils import DATA_ROOT, add_common_args, phi_psi, save, structure_png, superpose, tight_box

A_ORDER = [320, 348, 379, 413, 450]
A_METHODS = ["AlphaFold", "DCA", "ESM", "ANM"]
A_BOXES = {"AlphaFold": "blue", "DCA": "orange", "ESM": "green", "ANM": "red"}
A_POINTS = {"AlphaFold": "#377eb8", "DCA": "#ff7f00", "ESM": "#4daf4a", "ANM": "#e41a1c"}
RMSF_TEMPS = ["320", "348", "450"]                           # panel B
PCA_TEMPS = ["320", "413"]                                   # panel C
PHIPSI_TEMPS = ["320", "413"]                                # panel D
RMSD_TEMPS = ["320", "348", "379", "413", "450"]             # panel E


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", default="1jj2J00", help="the example domain of panels B-F")
    p.add_argument("--ensemble", default="tempformer1000_af_epoch175_min")
    p.add_argument("--structures", type=Path, help="PNG of the overlaid backbones, drawn in panel F")
    return add_common_args(p, "figure2_rmsf_ensembles.pdf").parse_args()


def build(data_root=DATA_ROOT, domain="1jj2J00", ensemble="tempformer1000_af_epoch175_min", structures=None):
    """Draw the figure and return it (the notebook calls this; main() saves what it returns)."""
    args = SimpleNamespace(data_root=Path(data_root), domain=domain, ensemble=ensemble,
                           structures=structures or structure_png(data_root, f"figure2_{domain}.png"))
    # paper-size text: the canvas is 28 in wide, so at a 7.2 in page width these print at ~0.26x
    plt.rcParams.update({"font.size": 24, "axes.labelsize": 29, "axes.titlesize": 29, "xtick.labelsize": 24,
                         "ytick.labelsize": 24, "legend.fontsize": 22, "axes.linewidth": 1.8,
                         "xtick.major.width": 1.8, "ytick.major.width": 1.8, "xtick.major.size": 7,
                         "ytick.major.size": 7, "pdf.fonttype": 42})

    root = args.data_root
    spearman_csv = root / "all_atom_tempformer/mdcath_test250/rmsf_spearman.csv"
    gen_dir = root / "all_atom_tempformer/mdcath_test250_1000samples" / args.ensemble / args.domain
    ref_npz = root / f"all_atom_tempformer/mdcath_test250_1000samples/reference/{args.domain}_md_reference.npz"

    def gen_ca(T):
        """mdtraj trajectory of the Ca atoms of the generated ensemble at T (coordinates in nm)."""
        top = md.load_topology(str(gen_dir / f"{args.domain}.{T}.top.pdb"))
        return md.load_dcd(str(gen_dir / f"{args.domain}.{T}.traj.dcd"), top=top, atom_indices=top.select("name CA"))

    ref = np.load(ref_npz)
    init = ref["init_ca"]                                                   # nm
    md_rmsf = {T: ref[f"rmsf_{T}"] for T in RMSF_TEMPS}
    md_xyz = {T: ref[f"ca_{T}"] for T in PCA_TEMPS}
    md_phipsi = {T: (ref[f"phi_{T}"].ravel(), ref[f"psi_{T}"].ravel()) for T in PHIPSI_TEMPS}

    # layout: top A | F (for the structure renders); below, left B (RMSF) over C (PCA), right E (deviation from
    # init) over D (phi/psi); the top row has the same column split as the rows below, so F sits above E and D
    fig = plt.figure(figsize=(28, 21))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.62, 1], hspace=0.2)
    top_row = outer[0].subgridspec(1, 2, width_ratios=[2.35, 1], wspace=0.28)
    lower = outer[1].subgridspec(1, 2, width_ratios=[2.35, 1], wspace=0.28)
    left = lower[0].subgridspec(2, 1, height_ratios=[1, 1.05], hspace=0.5)
    top = left[0].subgridspec(1, 3, wspace=0.42)
    bottom = left[1].subgridspec(1, 5, width_ratios=[1, 1, 0.28, 1, 1], wspace=0.07)
    right = lower[1].subgridspec(3, 1, height_ratios=[1.1, 1, 1], hspace=1.3)
    d_rows = [right[1].subgridspec(1, 2, wspace=0.07), right[2].subgridspec(1, 2, wspace=0.07)]
    b_axes, c_pairs, d_pairs = [], [], []        # for the aligned panel letters and temperature labels

    # ---- A: Spearman r of the RMSF with mdCATH, per test domain, method and temperature ----
    df_a = pd.read_csv(spearman_csv)
    df_a["Temperature"] = df_a["Temperature"].astype(int)
    ax_a = fig.add_subplot(top_row[0, 0])
    sns.boxplot(data=df_a, x="Temperature", y="Correlation", hue="Comparison", order=A_ORDER, hue_order=A_METHODS,
                palette=A_BOXES, showfliers=False, linewidth=1.2, ax=ax_a)
    sns.stripplot(data=df_a, x="Temperature", y="Correlation", hue="Comparison", order=A_ORDER, hue_order=A_METHODS,
                  palette=A_POINTS, dodge=True, jitter=0.12, size=4, alpha=0.55, edgecolor="black", linewidth=0.5,
                  ax=ax_a)
    handles, labels = ax_a.get_legend_handles_labels()
    ax_a.legend(handles[:4], labels[:4], title=None, frameon=True, loc="lower left", ncol=4, fontsize=28)
    for k, t in enumerate(A_ORDER):              # temperature brackets below each group's lowest whisker
        lows = []
        for m in A_METHODS:
            v = df_a.loc[(df_a.Temperature == t) & (df_a.Comparison == m), "Correlation"].dropna().to_numpy()
            if len(v):
                q1, q3 = np.percentile(v, [25, 75])
                lows.append(v[v >= q1 - 1.5 * (q3 - q1)].min())
        y = min(lows) - 0.06
        x0, x1 = k - 0.35, k + 0.35
        ax_a.plot([x0, x0, x1, x1], [y + 0.02, y, y, y + 0.02], color="red", linewidth=2.5, clip_on=False)
        ax_a.text(k, y - 0.015, str(t), color="red", ha="center", va="top", fontsize=30)
    ax_a.set_xticklabels([])                     # the temperatures are on the brackets
    ax_a.set_xlabel("Temperature (K)", fontsize=34)
    ax_a.set_ylabel("Spearman Correlation of RMSF", fontsize=30)
    ax_a.tick_params(labelsize=28)
    ax_a.set_ylim(-0.75, 1.05)

    # ---- B: per-residue RMSF, generated against MD ----
    for j, T in enumerate(RMSF_TEMPS):
        ax = fig.add_subplot(top[0, j])
        b_axes.append(ax)
        traj = gen_ca(T)
        assert traj.n_atoms == len(md_rmsf[T]), "generated and MD residues differ"
        ax.plot(md.rmsf(traj, traj, 0), color="red", linewidth=2.5, label="Generated")
        ax.plot(md_rmsf[T], color="purple", linewidth=2.5, label="MD")
        ax.set_title(f"{T} K")
        ax.set_xlabel("Residue Index")
        ax.set_ylabel("RMSF (nm)")
        ax.legend(loc="best")
        if j == 0:
            ax.text(-0.55, 0.5, args.domain, transform=ax.transAxes, rotation=90, ha="center", va="center",
                    fontsize=36)

    # ---- C: PCA of the MD Ca coordinates, generated ensemble and starting structure on the same components ----
    for p_, T in enumerate(PCA_TEMPS):
        X_md = superpose(md_xyz[T], init).reshape(len(md_xyz[T]), -1)
        X_gen = superpose(gen_ca(T).xyz, init).reshape(-1, X_md.shape[1])         # nm, as the MD frames
        mean = X_md.mean(0)
        _, _, Vt = np.linalg.svd(X_md - mean, full_matrices=False)
        proj = lambda X: (X - mean) @ Vt[:2].T                                     # noqa: E731
        P_md, P_gen, P_init = proj(X_md), proj(X_gen), proj(init.reshape(1, -1))
        ax_md = fig.add_subplot(bottom[0, 3 * p_])
        ax_gen = fig.add_subplot(bottom[0, 3 * p_ + 1], sharex=ax_md, sharey=ax_md)
        for ax, P, color, title in ((ax_md, P_md, "#4c78a8", "MD"), (ax_gen, P_gen, "#f28e2b", "Generated")):
            ax.scatter(P[:, 0], P[:, 1], s=10, color=color, alpha=0.6, linewidths=0)
            ax.scatter(*P_init[0], marker="x", s=140, color="black", linewidths=2.5, zorder=4, label="init")
            ax.set_title(title)
            ax.set_xlabel("PC 1")
            ax.legend(loc="best")
        ax_md.set_ylabel("PC 2")
        plt.setp(ax_gen.get_yticklabels(), visible=False)
        c_pairs.append((ax_md, ax_gen, T))

    # ---- D: phi/psi maps, MD against generated (log density, empty bins white, one scale per pair) ----
    edges = np.linspace(-np.pi, np.pi, 101)
    for p_, T in enumerate(PHIPSI_TEMPS):
        top_pdb = md.load_topology(str(gen_dir / f"{args.domain}.{T}.top.pdb"))
        gen_full = md.load_dcd(str(gen_dir / f"{args.domain}.{T}.traj.dcd"), top=top_pdb)
        gen_bb = [top_pdb.select(f"name {a}") for a in ("N", "CA", "C")]
        maps = []
        for phi, psi in (md_phipsi[T], phi_psi(gen_full.xyz, *gen_bb)):
            H = np.histogram2d(phi, psi, bins=[edges, edges])[0].T
            with np.errstate(divide="ignore"):
                maps.append(np.where(H > 0, np.log(H / H.sum()), np.nan))
        vmin, vmax = min(np.nanmin(m) for m in maps), max(np.nanmax(m) for m in maps)
        ax_md = fig.add_subplot(d_rows[p_][0, 0])
        ax_gen = fig.add_subplot(d_rows[p_][0, 1], sharex=ax_md, sharey=ax_md)
        for ax, H, title in ((ax_md, maps[0], "MD"), (ax_gen, maps[1], "Generated")):
            ax.imshow(H, origin="lower", extent=[-np.pi, np.pi, -np.pi, np.pi], cmap="viridis", vmin=vmin,
                      vmax=vmax, aspect="auto", interpolation="nearest")
            ax.set_title(title)
            ax.set_xlabel(r"$\phi$ [rad]")
        ax_md.set_ylabel(r"$\psi$ [rad]")
        plt.setp(ax_gen.get_yticklabels(), visible=False)
        d_pairs.append((ax_md, ax_gen, T))

    # ---- E: Ca RMSD of the generated structures from the starting structure ----
    ax = e_ax = fig.add_subplot(right[0])
    for T in RMSD_TEMPS:
        S = superpose(gen_ca(T).xyz, init)
        rmsd = np.sqrt(((S - init) ** 2).sum(-1).mean(-1))        # nm
        ax.hist(rmsd, bins=20, histtype="step", linewidth=2.8, label=f"{T}K")
    ax.set_title("Deviation from init")
    ax.set_xlabel("initRMSD [nm]")
    ax.set_ylabel("Counts")
    ax.legend(ncol=3, loc="upper right", fontsize=22, handlelength=1.0, columnspacing=0.8)

    # ---- F: the overlaid backbone renders, if a PNG was given ----
    ax_f = fig.add_subplot(top_row[0, 1])
    if args.structures:
        ax_f.imshow(plt.imread(args.structures))
    ax_f.axis("off")

    # ---- panel letters and temperature labels, in figure coordinates once the layout is drawn ----
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = lambda ax: tight_box(ax, fig, renderer)                                  # noqa: E731
    x_left = min(box(a)[0, 0] for a in (ax_a, b_axes[0], c_pairs[0][0])) - 0.008    # A, B and C share a left edge
    x_right = min(box(a)[0, 0] for a in (e_ax, d_pairs[0][0])) - 0.008              # F, E and D share another
    y_top = max(box(a)[1, 1] for a in b_axes + [e_ax])                              # B and E share a top line
    y_a = box(ax_a)[1, 1]                                                           # A and F share the first one
    for x, y, letter in ((x_left, y_a, "A"), (x_right, y_a, "F"), (x_left, y_top, "B"), (x_right, y_top, "E"),
                         (x_left, max(box(a)[1, 1] for pr in c_pairs for a in pr[:2]), "C"),
                         (x_right, max(box(a)[1, 1] for a in d_pairs[0][:2]), "D")):
        fig.text(x, y, letter, fontsize=54, fontweight="bold", fontfamily="serif", ha="right", va="top")
    for pairs in (c_pairs, d_pairs):
        for ax_md, ax_gen, T in pairs:                            # centred under each MD | generated pair
            y = min(box(a)[0, 1] for a in (ax_md, ax_gen)) - 0.004
            x = (ax_md.get_position().x0 + ax_gen.get_position().x1) / 2
            fig.text(x, y, f"{T} K", ha="center", va="top", fontsize=33, fontfamily="serif")
    return fig


def main():
    args = parse_args()
    fig = build(args.data_root, args.domain, args.ensemble, args.structures)
    save(fig, args.out, dpi=args.dpi)


if __name__ == "__main__":
    main()
