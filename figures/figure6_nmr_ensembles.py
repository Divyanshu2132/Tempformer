#!/usr/bin/env python
"""Figure 6: generated ensembles against NMR ensembles.

  A  absolute diversity error over the benchmark proteins, per method, worst to best by the median;
  B  RMSF mean absolute error over the same proteins;
  C  the NMR ensemble of the example protein (2KCA by default);
  D  its per-residue RMSF from every method, against the NMR profile;
  E  the generated ensembles of the example protein, drawn from the same view as C, each with its diversity error.

A and B read the per-protein rows written by evaluation/evaluate_nmr_benchmark.py
(NMR_benchmark/nmr_benchmark_per_protein.csv). C, D and E read the NMR models and the generated ensembles of the
example protein. The cartoons in C and E are PyMOL renders cached in NMR_benchmark/figure_<protein>/: the renders
shipped with the repository are reused, and --rerender makes them again (PyMOL in its own environment, see
--pymol; about a minute per ensemble).

  python figure6_nmr_ensembles.py
  python figure6_nmr_ensembles.py --protein 2KCA --out figure6.pdf
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mdtraj as md
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from figure_utils import DATA_ROOT, REPO, add_common_args, save, tight_box

sys.path.insert(0, str(REPO))
from evaluation import evaluate_nmr_benchmark as nmr                        # noqa: E402

ENSEMBLE_DIRS = {"tempformer1000_min": "tempformer1000_af_epoch175_min", "asamt": "asamt", "bio_emu": "bioemu",
                 "simple_fold": "simplefold_3B", "asam_atlas": "asam_atlas"}
LABELS = {"tempformer1000_min": "Tempformer (298K)", "asamt": "aSAMt (298K)", "asam_atlas": "aSAM (ATLAS)",
          "bio_emu": "BioEmu", "simple_fold": "SimpleFold 3B"}
PALETTE = {"tempformer1000_min": "#2a78d6", "asamt": "#eb6834", "asam_atlas": "#1baf7a", "bio_emu": "#eda100",
           "simple_fold": "#e87ba4"}                       # each method keeps its colour in both panels
TEMPERATURE = {"tempformer1000_min": 298.0}                # methods with ensembles at several T: the one plotted
N_CLUSTER = 20                                             # representatives rendered per generated ensemble
RMSF_MAX = 8.0                                             # A, top of the cartoon colour scale
CMAP = ListedColormap(plt.cm.viridis_r(np.linspace(0, 0.8, 256)))     # rigid yellow -> flexible blue
PYMOL = "pymol"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--protein", default="2KCA", help="the example protein of panels C-E")
    p.add_argument("--rerender", action="store_true", help="run PyMOL again although the renders exist")
    p.add_argument("--pymol", default=PYMOL, help="PyMOL executable (its own environment)")
    p.add_argument("--pymol-view", default="", help="PyMOL commands after orienting on the NMR ensemble")
    return add_common_args(p, "figure6_nmr_ensembles.pdf").parse_args()


def load_heavy(paths, top=None):
    """Heavy atoms of PDB files (one conformation each), or of a DCD with its topology."""
    t = md.load_dcd(str(paths[0]), top=str(top)) if top else md.load([str(p) for p in paths])
    return t.atom_slice(t.topology.select("protein and not element H"))


def medoids(t, n):
    """Medoid frames of the n average-linkage clusters of the pairwise Ca RMSD, largest cluster first."""
    if t.n_frames <= n:
        return np.arange(t.n_frames)
    D = np.stack([md.rmsd(t, t, i) for i in range(t.n_frames)])
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    lab = fcluster(linkage(squareform(D, checks=False), "average"), n, "maxclust")
    members = sorted((np.where(lab == c)[0] for c in np.unique(lab)), key=len, reverse=True)
    return np.array([m[D[np.ix_(m, m)].sum(1).argmin()] for m in members])


def render_with_pymol(pymol, fig_dir, pdbs, ensembles, rmsf, common, pngs, pses, view):
    """One PyMOL run: every ensemble from the same view, cartoons coloured per residue by its own RMSF."""
    norm = Normalize(0, RMSF_MAX)
    pml = [f"set max_threads, {len(os.sched_getaffinity(0))}", "bg_color white", "set ray_opaque_background, 0",
           "set cartoon_loop_radius, 0.25", "set ray_shadows, 0", "set specular, 0.15", "set antialias, 1"]
    pml += [f"load {p}, {p.stem}" for k in ensembles for p in pdbs[k]]        # one view that fits every ensemble
    pml += ["orient nmr_*", view, "zoom all, 2", "view figure, store", "delete all"]
    for k in ensembles:
        # one object per model, and dss on each one alone: dss of a multi-state object, or of all the overlaid
        # models at once, gives every model one consensus secondary structure, or none
        pml += [f"load {p}, {p.stem}" for p in pdbs[k]] + [f"dss {p.stem}" for p in pdbs[k]]
        pml += [f"group {k}, {k}_*", "hide everything", "show cartoon"]
        for i, v in zip(common, rmsf[k]):
            r, g, b, _ = CMAP(norm(v))
            pml += [f"set_color c_{k}_{i}, [{r:.3f}, {g:.3f}, {b:.3f}]", f"color c_{k}_{i}, {k}_* and resi {i}"]
        pml += ["view figure, recall, animate=0", f"png {pngs[k]}, width=1200, height=1200, dpi=300, ray=1",
                f"save {pses[k]}", "delete all"]
    (fig_dir / "render.pml").write_text("\n".join(pml) + "\n")
    subprocess.run([pymol, "-cq", str(fig_dir / "render.pml")], check=True, capture_output=True)


def benchmark_rows(csv_path):
    """The per-protein benchmark rows, one temperature per method."""
    rows = pd.read_csv(csv_path)
    rows = rows[rows["method"].isin(ENSEMBLE_DIRS)]            # drops predictions from an older cache
    rows = rows[[TEMPERATURE.get(m, T) == T for m, T in zip(rows["method"], rows["T"])]]
    assert rows.groupby("method")["T"].nunique().max() == 1, "a method still has several temperatures"
    return rows


def build(data_root=DATA_ROOT, protein="2KCA", rerender=False, pymol=PYMOL, pymol_view=""):
    """Draw the figure and return it (the notebook calls this; main() saves what it returns)."""
    root = Path(data_root)
    bench = root / "03_NMR_ensemble_benchmark"
    nmr_dir = root / "all_atom_tempformer/NMR_benchmark"
    ensembles_root = {k: nmr_dir / v for k, v in ENSEMBLE_DIRS.items()}
    fig_dir = nmr_dir / f"figure_{protein}"
    fig_dir.mkdir(exist_ok=True)
    rows = benchmark_rows(nmr_dir / "nmr_benchmark_per_protein.csv")
    print(nmr.summarize(rows).round(3).to_string(index=False))

    # git does not keep file times, so the written-ensemble check of evaluate_nmr_benchmark cannot be used here
    nmr.finished = lambda top, dcd: top.exists() and dcd.exists()

    # ---- ensembles, cut to the FASTA residues all of them have and numbered by FASTA position ----
    fasta = "".join(l.strip() for l in open(bench / f"fasta/{protein}.fasta") if not l.startswith(">"))
    ens = {"nmr": load_heavy(sorted((bench / f"native_ensembles/{protein}").glob("*.pdb")))}
    for name, r in ensembles_root.items():
        (_, _, paths, top), = [e for e in nmr.ensembles_of(name, r, protein) if TEMPERATURE.get(name, e[1]) == e[1]]
        ens[name] = load_heavy(paths, top)
    for t in ens.values():
        res = [t.topology.atom(a).residue for a in t.topology.select("name CA")]
        pos = dict(zip((r.index for r in res), nmr.fasta_index("".join(r.code or "X" for r in res), fasta)))
        for r in t.topology.residues:
            r.resSeq = pos.get(r.index, -1) + 1            # 0: residue without CA or outside the FASTA
    common = sorted(set.intersection(*({r.resSeq for r in t.topology.residues} - {0} for t in ens.values())))
    ens = {k: t.atom_slice([a.index for a in t.topology.atoms if a.residue.resSeq in common])
           for k, t in ens.items()}
    ca = {k: t.topology.select("name CA") for k, t in ens.items()}
    assert all(len(c) == len(common) for c in ca.values())

    rmsf = {k: nmr.rmsf(t.atom_slice(ca[k])) for k, t in ens.items()}               # A, as in the benchmark
    div = {k: nmr.mean_pairwise_rmsd(t.atom_slice(ca[k])) for k, t in ens.items()}
    mae = {k: float(np.abs(rmsf[k] - rmsf["nmr"]).mean()) for k in ensembles_root}
    order = sorted(ensembles_root, key=mae.get, reverse=True)                      # panel E: worst -> best

    # ---- one frame for every structure: the rigid half of the NMR Ca (lowest NMR RMSF), NMR mean, centred ----
    core = np.where(rmsf["nmr"] <= np.median(rmsf["nmr"]))[0]
    ref = ens["nmr"].atom_slice(ca["nmr"])
    ref.superpose(ref, 0, atom_indices=core)
    ref = md.Trajectory(ref.xyz.mean(0, keepdims=True), ref.topology)
    ref.xyz -= ref.xyz[0, core].mean(0)                    # small coordinates: the PDB columns stay apart
    for k, t in ens.items():
        t.superpose(ref, 0, atom_indices=ca[k][core], ref_atom_indices=core)

    pngs = {k: fig_dir / f"{protein}_{k}.png" for k in ens}
    pses = {k: fig_dir / f"{protein}_{k}.pse" for k in ens}
    if rerender or not all(p.exists() for p in pngs.values()):
        # PDBs, one model per file: the NMR models and the cluster medoids of each generated ensemble
        pdbs = {}
        for k, t in ens.items():
            keep = np.arange(t.n_frames) if k == "nmr" else medoids(t.atom_slice(ca[k]), N_CLUSTER)
            b = rmsf[k][np.searchsorted(common, [a.residue.resSeq for a in t.topology.atoms])]
            (fig_dir / k).mkdir(exist_ok=True)
            for p in (fig_dir / k).glob("*.pdb"):          # no models left over from a run with more clusters
                p.unlink()
            pdbs[k] = [fig_dir / k / f"{k}_{j:02d}.pdb" for j in range(1, len(keep) + 1)]
            for p, f in zip(pdbs[k], keep):
                t[f].save_pdb(str(p), bfactors=b)
        print("rendering the ensembles with PyMOL (~1 min each)...")
        render_with_pymol(pymol, fig_dir, pdbs, ens, rmsf, common, pngs, pses, pymol_view)
    imgs = {k: plt.imread(p) for k, p in pngs.items()}
    alpha = np.any([im[..., 3] > 0 for im in imgs.values()], axis=0)               # one crop for all: same scale
    (y0, y1), (x0, x1) = [np.where(alpha.any(axis))[0][[0, -1]] for axis in (1, 0)]
    imgs = {k: im[max(y0 - 20, 0):y1 + 20, max(x0 - 20, 0):x1 + 20] for k, im in imgs.items()}

    # ---- figure: A-D (benchmark boxes, NMR ensemble, RMSF profiles), E (generated ensembles) ----
    # paper-size text: the canvas is 22 in wide, so at a 7.2 in page width these print at ~0.33x
    plt.rcParams.update({"font.size": 20, "axes.labelsize": 22, "axes.titlesize": 23, "xtick.labelsize": 19,
                         "ytick.labelsize": 19, "legend.fontsize": 17, "axes.linewidth": 1.5,
                         "xtick.major.width": 1.5, "ytick.major.width": 1.5, "xtick.major.size": 6,
                         "ytick.major.size": 6, "pdf.fonttype": 42})
    h_e = 3.6 * imgs["nmr"].shape[0] / imgs["nmr"].shape[1] + 2.0        # in: image of a row-E panel + text
    fig = plt.figure(figsize=(22, 9.4 + h_e))
    outer = fig.add_gridspec(2, 1, height_ratios=[5.2, h_e], hspace=0.75)          # room above the E letter
    row1 = outer[0].subgridspec(1, 4, width_ratios=[1.1, 1.1, 1.05, 1.45], wspace=0.38)
    row2 = outer[1].subgridspec(1, 6, width_ratios=[1] * 5 + [0.06], wspace=0.08)

    # ---- A, B: absolute diversity error and RMSF MAE over the proteins, worst -> best by the median ----
    ax_a, ax_b = fig.add_subplot(row1[0, 0]), fig.add_subplot(row1[0, 1])
    mean_props = {"marker": "D", "markerfacecolor": "black", "markeredgecolor": "white", "markersize": 9}
    for ax, col, ylabel in ((ax_a, "div_err", "Absolute diversity error (\u00c5)"),
                            (ax_b, "rmsf_mae", "RMSF MAE (\u00c5)")):
        box_order = rows.groupby("method")[col].median().sort_values(ascending=False).index.tolist()
        sns.boxplot(data=rows, x="method", y=col, order=box_order, palette=PALETTE, showfliers=False,
                    showmeans=True, width=0.6, linewidth=1.4, ax=ax, meanprops=mean_props)
        ax.legend(handles=[Line2D([], [], linestyle="none", label="Mean", **mean_props)], loc="upper right",
                  frameon=False, handletextpad=0.2)
        ax.set_xticklabels([LABELS[m] for m in box_order], rotation=45, ha="right", rotation_mode="anchor")
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)

    # ---- C: the NMR ensemble ----
    ax_c = fig.add_subplot(row1[0, 2])
    ax_c.imshow(imgs["nmr"])
    ax_c.set_title("NMR ensemble", fontweight="bold", fontsize=20)
    ax_c.text(0.5, -0.02, f"Ensemble diversity = {div['nmr']:.2f} \u00c5", transform=ax_c.transAxes, ha="center",
              va="top")
    ax_c.axis("off")

    # ---- D: per-residue RMSF of the example protein, with the MAE to the NMR profile in the legend ----
    ax_d = fig.add_subplot(row1[0, 3])
    ax_d.plot(common, rmsf["nmr"], color="0.35", linewidth=2.8, label="NMR ensemble", zorder=6)
    for z, k in enumerate(order):                                                  # best on top
        ax_d.plot(common, rmsf[k], color=PALETTE[k], linewidth=2,
                  label=f"{LABELS[k]}, MAE = {mae[k]:.2f} \u00c5", zorder=z)
    h, l = ax_d.get_legend_handles_labels()
    ax_d.legend(h[:1] + h[:0:-1], l[:1] + l[:0:-1], frameon=False, fontsize=15, loc="upper center",
                handlelength=1.4)
    ax_d.set_xlabel("Residue index")
    ax_d.set_ylabel("RMSF (\u00c5)")
    ax_d.set_ylim(0, 1.5 * max(r.max() for r in rmsf.values()))                    # head room for the legend
    ax_d.set_title(protein, fontsize=20)

    # ---- E: the generated ensembles (cluster medoids) from the NMR view, with their diversity error ----
    e_axes = []
    for j, k in enumerate(order):
        ax = fig.add_subplot(row2[0, j])
        ax.imshow(imgs[k])
        ax.set_title(LABELS[k], fontweight="bold", fontsize=20)
        ax.text(0.5, -0.02, f"Diversity error\n{abs(div[k] - div['nmr']):.2f} \u00c5", transform=ax.transAxes,
                ha="center", va="top")
        ax.axis("off")
        e_axes.append(ax)
    cb = fig.colorbar(plt.cm.ScalarMappable(Normalize(0, RMSF_MAX), CMAP), cax=fig.add_subplot(row2[0, 5]),
                      extend="max")
    cb.set_label("RMSF (\u00c5)")

    # ---- panel letters: on one line above each row, left-aligned with their panel (A and E share a column) ----
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = lambda ax: tight_box(ax, fig, renderer)                                  # noqa: E731
    x_left = min(box(a)[0, 0] for a in (ax_a, e_axes[0]))
    top1, top2 = (max(box(a)[1, 1] for a in axs) + 0.004 for axs in ((ax_a, ax_b, ax_c, ax_d), e_axes))
    for x, y, letter in ((x_left, top1, "A"), (box(ax_b)[0, 0], top1, "B"), (box(ax_c)[0, 0], top1, "C"),
                         (box(ax_d)[0, 0], top1, "D"), (x_left, top2, "E")):
        fig.text(x, y, letter, fontsize=40, fontweight="bold", fontfamily="serif", ha="left", va="bottom")
    return fig


def main():
    args = parse_args()
    fig = build(args.data_root, args.protein, args.rerender, args.pymol, args.pymol_view)
    save(fig, args.out, dpi=args.dpi)


if __name__ == "__main__":
    main()
