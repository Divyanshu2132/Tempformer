#!/usr/bin/env python
"""Figure 3: helix content and residue contacts of generated and MD ensembles.

  A  alpha-helix frequency along the sequence of one test domain (1r6bX03 by default) in the mdCATH reference
     (top) and in the generated ensemble (bottom), at the five training temperatures;
  B  the two profiles overlaid at 320 and 450 K;
  C  contact maps at 320 and 450 K, Tempformer below the diagonal and MD above it;
  D  left empty for the generated structures at the five temperatures (--structures to fill it);
  E  mean absolute error between the generated and mdCATH helix profiles over the 250 test domains at each
     temperature, for Tempformer conditioned on AlphaFold2, DCA or ESM-2 features, with 95% bootstrap confidence
     intervals of the mean over domains (1,000 resamples).

Definitions, as the analysis computes them:
  helix     8-state DSSP, H only, on both sides: mdCATH's stored per-frame DSSP, and mdtraj's
            compute_dssp(simplified=False) for the generated structures;
  contacts  Ca-Ca closer than 0.8 nm with |i - j| >= 3 (the nearer band is zeroed), as a frequency over the
            ensemble, drawn as log10 and clipped at 1e-4.
  The MD side of A and B uses the DSSP of every stored frame; the contact maps use the coordinate frames of the
  same snapshot file.

  python figure3_helix_contacts.py
  python figure3_helix_contacts.py --domain 1r6bX03 --out figure3.pdf
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import h5py
import matplotlib.pyplot as plt
import mdtraj as md
import numpy as np
import pandas as pd
import seaborn as sns

from figure_utils import DATA_ROOT, add_common_args, save, structure_png, tight_box

METHODS = {"AF": "tempformer1000_af_epoch175_min", "DCA": "tempformer1000_dca_epoch115_min",
           "ESM": "tempformer1000_esm_epoch210_min"}
TEMPS = ["320", "348", "379", "413", "450"]
CMP_TEMPS = ["320", "450"]                    # panel B (MD against generated) and panel C (contact maps)
CONTACT_CUT = 0.8                             # nm, Ca-Ca; contacts need |i - j| >= 3
EPS = 1e-4                                    # contact frequencies are clipped here before log10
E_COLORS = {"AF": "#2a78d6", "DCA": "#eb6834", "ESM": "#1baf7a"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", default="1r6bX03", help="the example domain of panels A-C")
    p.add_argument("--structures", type=Path, help="PNG of the generated structures, drawn in panel D")
    return add_common_args(p, "figure3_helix_contacts.pdf").parse_args()


def md_helix(rep):
    """alpha-helix (DSSP 'H') frequency per residue of one mdCATH replica, over every frame."""
    return (rep["dssp_all_frames" if "dssp_all_frames" in rep else "dssp"][:] == b"H").mean(0)


def gen_helix(gen_dir, dom, T):
    """alpha-helix (DSSP 'H', 8-state as mdCATH) frequency per residue of a generated ensemble."""
    p = gen_dir / f"{dom}.{T}"
    return (md.compute_dssp(md.load_dcd(f"{p}.traj.dcd", top=f"{p}.top.pdb"), simplified=False) == "H").mean(0)


def contact_freq(X):
    """Frequency of Ca-Ca contacts (< CONTACT_CUT nm, |i - j| >= 3) over the frames of X (n, L, 3) in nm."""
    L = X.shape[1]
    C = np.zeros((L, L))
    for k in range(0, len(X), 200):                                    # in chunks, for long MD
        C += (np.linalg.norm(X[k:k + 200, :, None] - X[k:k + 200, None], axis=-1) < CONTACT_CUT).sum(0)
    C /= len(X)
    C[np.abs(np.subtract.outer(np.arange(L), np.arange(L))) < 3] = 0.0
    return C


def helix_mae_table(test_dir, snapshots_dir, csv_path):
    """Panel E's table, from its cache; recomputed from the 250 test domains' ensembles if the cache is missing."""
    if csv_path.exists():
        return pd.read_csv(csv_path)
    rows = []
    for dom in sorted(p.name for p in (test_dir / METHODS["AF"]).iterdir() if p.is_dir()):
        with h5py.File(snapshots_dir / f"mdcath_snapshots_{dom}.h5", "r") as f:
            ref = {T: np.mean([md_helix(f[dom][T][r]) for r in f[dom][T]], axis=0) for T in TEMPS}
        for m, sub in METHODS.items():
            for T in TEMPS:
                if (test_dir / sub / dom / f"{dom}.{T}.traj.dcd").exists():
                    rows.append({"Domain": dom, "Method": m, "Temperature": int(T),
                                 "MAE": np.abs(gen_helix(test_dir / sub / dom, dom, T) - ref[T]).mean()})
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    return df


def build(data_root=DATA_ROOT, domain="1r6bX03", structures=None):
    """Draw the figure and return it (the notebook calls this; main() saves what it returns)."""
    args = SimpleNamespace(data_root=Path(data_root), domain=domain,
                           structures=structures or structure_png(data_root, f"figure3_{domain}.png"))
    # paper-size text: the canvas is 26 in wide, so at a 7.2 in page width these print at ~0.28x
    plt.rcParams.update({"font.size": 26, "axes.labelsize": 30, "axes.titlesize": 30, "xtick.labelsize": 26,
                         "ytick.labelsize": 26, "legend.fontsize": 24, "axes.linewidth": 1.8,
                         "xtick.major.width": 1.8, "ytick.major.width": 1.8, "xtick.major.size": 7,
                         "ytick.major.size": 7, "pdf.fonttype": 42})

    root = args.data_root
    test = root / "all_atom_tempformer/mdcath_test250"
    helix_csv = test / "alpha_helix_mae.csv"
    # generated: the 1,000-structure ensemble if there is one, else the 50 of mdcath_test250 (AF)
    gen_dir = root / "all_atom_tempformer/mdcath_test250_1000samples" / METHODS["AF"] / args.domain
    if not gen_dir.exists():
        gen_dir = test / METHODS["AF"] / args.domain
    # MD: the full mdCATH file if it was downloaded, else the snapshot file (DSSP of every frame)
    md_h5 = root / f"all_atom_tempformer/mdcath_test250_1000samples/data/mdcath_dataset_{args.domain}.h5"
    if not md_h5.exists():
        md_h5 = root / f"filtered_train_data/mdcath_snapshots_{args.domain}.h5"

    # ---- data of the example domain ----
    with h5py.File(md_h5, "r") as f:
        g = f[args.domain]
        pdb = g["pdbProteinAtoms"][()]
        atoms = [l for l in (pdb.decode() if isinstance(pdb, bytes) else str(pdb)).splitlines()
                 if l.startswith("ATOM")]
        ca_idx = [k for k, l in enumerate(atoms) if l[12:16].strip() == "CA"]
        md_prof = {T: np.mean([md_helix(g[T][r]) for r in g[T]], axis=0) for T in TEMPS}
        md_cmap = {T: contact_freq(0.1 * np.concatenate([g[T][r]["coords"][:][:, ca_idx] for r in g[T]]))
                   for T in CMP_TEMPS}                                            # A -> nm
    gen_prof = {T: gen_helix(gen_dir, args.domain, T) for T in TEMPS}
    gen_cmap = {}
    for T in CMP_TEMPS:
        top = md.load_topology(str(gen_dir / f"{args.domain}.{T}.top.pdb"))
        gen_cmap[T] = contact_freq(md.load_dcd(str(gen_dir / f"{args.domain}.{T}.traj.dcd"), top=top,
                                               atom_indices=top.select("name CA")).xyz)
    assert all(len(gen_prof[T]) == len(md_prof[T]) for T in TEMPS), "generated and MD residues differ"
    df_e = helix_mae_table(test, root / "filtered_train_data", helix_csv)

    # layout: top, A (helix profiles at every T) | B (MD against generated) | C (contact maps); below, D (the
    # structure renders) under A and B, E (helix MAE over the test set) under C
    fig = plt.figure(figsize=(26, 17))
    outer = fig.add_gridspec(2, 2, width_ratios=[2.3, 0.9], height_ratios=[2.05, 1], wspace=0.13, hspace=0.2,
                             left=0.095, right=0.97, top=0.95, bottom=0.06)
    helix = outer[0, 0].subgridspec(2, 2, hspace=0.3, wspace=0.12)
    cmaps = outer[0, 1].subgridspec(2, 1, hspace=0.3)

    # ---- A: helix profile at every temperature, MD and generated ----
    a_axes = []
    for row, (prof, title) in enumerate(((md_prof, "MDCATH"), (gen_prof, "Generated"))):
        ax = fig.add_subplot(helix[row, 0])
        a_axes.append(ax)
        for T in TEMPS:
            ax.plot(prof[T], lw=2.5, label=T)
        ax.set_title(rf"$\alpha$ helix profile ({title})")
        ax.set_ylabel(r"$\alpha$ helix frequency")
        ax.legend(ncol=5, loc="upper center", columnspacing=0.6, handlelength=1.0, handletextpad=0.4)

    # ---- B: MD against generated at the two compared temperatures ----
    b_axes = []
    for row, T in enumerate(CMP_TEMPS):
        ax = fig.add_subplot(helix[row, 1], sharex=a_axes[0])
        b_axes.append(ax)
        ax.plot(md_prof[T], lw=2.5, label="MDCATH")
        ax.plot(gen_prof[T], lw=2.5, label="Generated")
        ax.set_title(f"{T} K")
        ax.legend(ncol=2, loc="upper center", columnspacing=1.0)
    for ax in a_axes + b_axes:
        ax.set_ylim(0, 1.42)
        ax.set_yticks([0, 0.5, 1.0])
    for ax in (a_axes[1], b_axes[1]):
        ax.set_xlabel("Residue index")

    # ---- C: log10 contact frequency, generated below the diagonal, MD above ----
    c_axes = []
    for row, T in enumerate(CMP_TEMPS):
        L = len(md_cmap[T])
        M = np.where(np.tril(np.ones((L, L), bool), -1), gen_cmap[T], md_cmap[T])
        ax = fig.add_subplot(cmaps[row, 0], anchor="W")                 # square maps, flush with E's left edge
        c_axes.append(ax)
        im = ax.imshow(np.log10(np.clip(M, EPS, 1.0)), origin="upper", cmap="cividis", vmin=np.log10(EPS), vmax=0,
                       interpolation="nearest")
        ax.plot([0, L - 1], [0, L - 1], color="white", lw=1.5)
        ax.set_title(("(\u25e3 Tempformer, \u25e5 MD)\n" if row == 0 else "") + f"{T} K")
        ax.set_ylabel("Residue index")
    c_axes[1].set_xlabel("Residue index")

    # ---- D: the generated structures, if a PNG was given ----
    ax_d = fig.add_subplot(outer[1, 0])
    if args.structures:
        ax_d.imshow(plt.imread(args.structures))
    ax_d.axis("off")

    # ---- E: helix-profile MAE over the test domains (bars: the mean, with 95% bootstrap CIs) ----
    ax_e = fig.add_subplot(outer[1, 1])
    sns.barplot(data=df_e, x="Temperature", y="MAE", hue="Method", hue_order=list(METHODS), palette=E_COLORS,
                order=[int(T) for T in TEMPS], errorbar=("ci", 95), n_boot=1000, seed=0, ax=ax_e)
    ax_e.set_title(r"$\alpha$-helix (Generated vs MDCATH)")
    ax_e.set_xlabel("Temperature (K)")
    ax_e.set_ylim(0, ax_e.get_ylim()[1] * 1.3)                          # room for the legend above the bars
    ax_e.legend(title=None, ncol=3, loc="upper center")

    # ---- colour bar next to the (square) contact maps, then the panel letters, once the layout is drawn ----
    fig.canvas.draw()
    p0, p1 = c_axes[0].get_position(), c_axes[1].get_position()
    cax = fig.add_axes([p0.x1 + 0.008, p1.y0, 0.011, p0.y1 - p1.y0])
    fig.colorbar(im, cax=cax).set_label(r"$\log_{10}$ contact freq.")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = lambda ax: tight_box(ax, fig, renderer)                                  # noqa: E731
    x_a = min(box(a)[0, 0] for a in a_axes) + 0.012
    x_b = min(box(a)[0, 0] for a in b_axes) + 0.012
    x_c = min(box(a)[0, 0] for a in c_axes + [ax_e]) + 0.012          # C and E share one left edge
    y_top = max(box(a)[1, 1] for a in a_axes + b_axes + c_axes)       # A, B and C share the top line
    y_low = box(ax_e)[1, 1]                                           # D and E share the second one
    for x, y, letter in ((x_a, y_top, "A"), (x_b, y_top, "B"), (x_c, y_top, "C"), (x_a, y_low, "D"),
                         (x_c, y_low, "E")):
        fig.text(x, y, letter, fontsize=50, fontweight="bold", fontfamily="serif", ha="right", va="top")
    y_mid = (a_axes[0].get_position().y1 + a_axes[1].get_position().y0) / 2       # example domain, left of A
    fig.text(min(box(a)[0, 0] for a in a_axes) - 0.006, y_mid, args.domain, rotation=90, ha="right", va="center",
             fontsize=36)
    return fig


def main():
    args = parse_args()
    fig = build(args.data_root, args.domain, args.structures)
    save(fig, args.out, dpi=args.dpi)


if __name__ == "__main__":
    main()
