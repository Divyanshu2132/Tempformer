#!/usr/bin/env python
"""Figure 5: apparent melting temperatures and mutational stability changes from generated ensembles.

  A  apparent melting temperature of 61 proteins from Tempformer and aSAMt ensembles against the experimental
     melting temperature (melting/tm_ss_tempformer1000_vs_asamt.csv, written by evaluation/ss_melting_tm.py);
  B  left, the fraction of native secondary structure retained from 280 to 500 K by the ribosomal L30E proteins of
     a mesophile (1CN7) and a hyperthermophile (1H7M), with two-state fits; right, their generated alpha-helix
     frequency profiles at 420 K;
  C  Spearman correlation between the experimental stability changes of 267 mutants and the mutational change in
     four descriptors of the generated ensembles, at the five training temperatures
     (point_mutation/stability_correlation/, written by evaluation/evaluate_point_mutation.py);
  D  as in B, for the three-helix protein 2JWS and its Ile24->Asp mutant and for the designed helix bundle HHH_rd1
     and its Ile7->Pro mutant, with helix profiles at 380 K; red lines mark the mutation sites;
  E  left empty for the generated structures of the three pairs (--structures to fill it).

Two definitions of the apparent melting temperature are in play, and they differ by a few kelvin:
  panel A  the CSV's value, the temperature where the native secondary structure kept first falls below half,
           linearly interpolated between the sampled temperatures (evaluation/ss_melting_tm.py --threshold 0.5);
  B and D  the midpoint Tm of the fitted two-state curve (1CN7: 414 K fitted against 408 K crossing).
--tm-definition crossing prints the crossing in B and D as well, so that one definition is used throughout.

  python figure5_melting_mutations.py
  python figure5_melting_mutations.py --tm-definition crossing --out figure5.pdf
"""
import argparse
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import mdtraj as md
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.optimize import curve_fit
from scipy.stats import spearmanr

from figure_utils import DATA_ROOT, add_common_args, save, structure_png

# A: predicted against experimental Tm
SCATTER = {"tempformer1000": ("Tempformer", "#2a78d6"), "asamt": ("aSAMt", "#eb6834")}
# B: melting of two proteins
MODEL = "tempformer1000"
PROTEINS = {"1CN7": "#d63ad6", "1H7M": "#3b7d23"}        # protein: colour
T_RES = 420                                              # temperature of the per-residue panel (K)
NORMALIZE = True                                         # divide each curve by its lowest-T value (folded = 1)
# C: stability correlation with ddG_exp
BAR_TEMPS = [320, 348, 379, 413, 450]
MODELS = {"tempformer1000_af_epoch175_min": ("Tempformer", None),        # solid
          "asamt": ("aSAMt", "////")}                                    # hatched
CHANGES = {"ddg_ens": (r"$\Delta\Delta$G$_{ens}$", "#2a78d6"), "dq": (r"$\Delta$Q", "#eb6834"),
           "drmsd": (r"$\Delta$RMSD", "#1baf7a"), "dnative_ss": (r"$\Delta$SS", "#eda100")}
EXPECTED = {"ddg_ens": "+", "dq": "\u2212", "drmsd": "+", "dnative_ss": "\u2212"}
SURFACE, INK, INK_2 = "#fcfcfb", "#0b0b0b", "#52514e"
# D: wild type against point mutant, one row per pair (wild type first, then mutant)
PAIRS = [{"2JWS": "#d63ad6", "2JWS_I24D": "#3b7d23"}, {"HHH_rd1": "#d63ad6", "HHH_rd1_I7P": "#3b7d23"}]
PM_TEMPS = np.arange(280, 501, 20)                       # K
PM_T_RES = 380                                           # temperature of the per-residue panels (K)
PM_NORM = False                                          # False keeps the WT/mutant offset at low T
D_LABEL, D_TICK, D_LEGEND = 25, 22, 22                   # the small panels of D
LETTER = 50
# E: the structure slots, in order
STRUCTURE_SLOTS = ["1CN7 / 1H7M", "2JWS / 2JWS_I24D", "HHH_rd1 / HHH_rd1_I7P"]
SLOT_RENDERS = ["figure5_1CN7_1H7M.png", "figure5_2JWS_2JWS_I24D.png",
                "figure5_HHH_rd1_HHH_rd1_I7P.png"]      # written by render_structures.py


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--structures", nargs="+", type=Path,
                   help=f"up to three PNGs for panel E, in the order {STRUCTURE_SLOTS}")
    p.add_argument("--hide-empty-slots", action="store_true",
                   help="leave panel E blank instead of drawing dashed placeholders")
    p.add_argument("--tm-definition", choices=["fit", "crossing"], default="fit",
                   help="the Tm printed in B and D: the fitted midpoint (default) or the 0.5 crossing of panel A")
    return add_common_args(p, "figure5_melting_mutations.pdf").parse_args()


def two_state(T, fN, fU, Tm, dT):
    return fU + (fN - fU) / (1 + np.exp((T - Tm) / dT))


def crossing_tm(T, y, threshold=0.5):
    """First temperature where y drops below threshold, linearly interpolated (NaN outside the range)."""
    below = np.nonzero(y < threshold)[0]
    if y[0] < threshold or not len(below):
        return np.nan
    i = below[0]
    return T[i - 1] + (y[i - 1] - threshold) * (T[i] - T[i - 1]) / (y[i - 1] - y[i])


def fit_fsf(ax, temps, y, color, s, lw, definition="fit"):
    """Folded-state-fraction points and their two-state fit; returns Tm and a legend handle (marker + line)."""
    p0 = [y[:3].mean(), y[-3:].mean(), temps[np.argmin(abs(y - (y.max() + y.min()) / 2))], 15]
    (fN, fU, Tm, dT), _ = curve_fit(two_state, temps, y, p0=p0,
                                    bounds=([0, 0, temps.min() - 100, 1], [1.5, 1, temps.max() + 100, 100]))
    Tfine = np.linspace(temps.min(), temps.max(), 300)
    ax.scatter(temps, y, s=s, color=color, zorder=3)
    ax.plot(Tfine, two_state(Tfine, fN, fU, Tm, dT), color=color, lw=lw)
    if definition == "crossing":
        Tm = crossing_tm(temps, y)
    return Tm, Line2D([], [], color=color, lw=lw, marker="o", markersize=np.sqrt(s))


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def panel_tm(ax, csv):
    df = pd.read_csv(csv)
    for m, (name, color) in SCATTER.items():
        d = df[df[f"Tm_{m}_status"] == "ok"]
        x, y = d.Tm_exp_K.to_numpy(), d[f"Tm_{m}_K"].to_numpy()
        rho, p = spearmanr(x, y)
        label = f"{name}: \u03c1 = {rho:.2f}, p = " + (f"{p:.0e}" if p < 1e-3 else f"{p:.3f}")
        ax.scatter(x, y, s=110, color=color, edgecolor="white", linewidth=1, zorder=3, label=label)
        k, b = np.polyfit(x, y, 1)
        xs = np.array([x.min() - 3, x.max() + 3])
        ax.plot(xs, k * xs + b, ls="--", color=color, lw=3, zorder=2)
    ax.set_xlabel("Experimental Tm (K)")
    ax.set_ylabel("Predicted Tm (K)")
    ax.set_ylim(None, 560)                                             # room for the legend above the points
    ax.grid(color="#e5e4e0", lw=1, zorder=0)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.04, 1.0), handletextpad=0.05, borderaxespad=0.1,
              markerscale=1.3, frameon=False, fontsize=22)
    style(ax)


def panel_melting(ax1, ax2, csv, ens_dir, tm_definition="fit"):
    df = pd.read_csv(csv).set_index("protein")
    ss_cols = [c for c in df.columns if c.startswith(f"ss_{MODEL}_")]
    temps = np.array([float(c.split("_")[-1][:-1]) for c in ss_cols])
    handles = []
    for pdb, color in PROTEINS.items():
        # left: native SS kept against T, with the two-state fit
        y = df.loc[pdb, ss_cols].to_numpy(float)
        if NORMALIZE:
            y = y / y[0]
        Tm, h = fit_fsf(ax1, temps, y, color, s=130, lw=3.5, definition=tm_definition)
        handles.append((h, f"{pdb} (Tm {Tm:.0f} K)"))
        # right: per-residue helix frequency at T_RES
        top = ens_dir / pdb / f"{pdb}.{T_RES}.top.pdb"
        traj = md.load_dcd(str(ens_dir / pdb / f"{pdb}.{T_RES}.traj.dcd"), top=str(top))
        ss = md.compute_dssp(traj)                                     # (frames, L), 3-state H/E/C
        if pdb == "1CN7":
            ss = ss[:, 3:len(ss[0])]                                   # drop the first 3 residues (not in the PDB)
        ax2.plot(np.arange(ss.shape[1]), np.isin(ss, ["H"]).mean(0), color=color, lw=3.5)
    ax1.set_xlabel("Temperature (K)")
    ax1.set_ylabel("Folded state fraction")
    ax1.set_ylim(-0.05, 1.05)
    ax1.legend(*zip(*handles), ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(0.1, 1.02),
               handlelength=1.6, columnspacing=1.5)                    # shared by both B panels
    ax2.set_xlabel(f"Residue index ({T_RES} K)")
    ax2.set_ylabel("Helix frequency")
    ax2.set_ylim(0, 1)
    for ax in (ax1, ax2):
        style(ax)


def panel_mutation(ax1, ax2, pair, pm_ens, pm_ref, tm_definition="fit"):
    wt, mut = pair
    tag = mut.split("_")[-1]                                           # e.g. "I7P"
    mut_idx = int(tag[1:-1]) - 1                                       # 0-based residue index of the mutation
    handles = []
    for pdb, color in pair.items():
        ref = md.compute_dssp(md.load(glob(str(pm_ref / f"{pdb}_unrelaxed_rank_001_*.pdb"))[0]))[0]
        native = np.isin(ref, ["H", "E"])                              # residues in helix/strand in the AF model
        y, helix_T = [], None
        for T in PM_TEMPS:
            traj = md.load_dcd(str(pm_ens / pdb / f"{pdb}.{T}.traj.dcd"),
                               top=str(pm_ens / pdb / f"{pdb}.{T}.top.pdb"))
            ss = md.compute_dssp(traj)                                 # (frames, L), 3-state H/E/C
            y.append((ss[:, native] == ref[native]).mean())            # native SS kept
            if T == PM_T_RES:
                helix_T = (ss == "H").mean(0)
        y = np.array(y)
        if PM_NORM:
            y = y / y[0]
        label = pdb if pdb == wt else tag                              # e.g. "2JWS" and "I24D"
        Tm, h = fit_fsf(ax1, PM_TEMPS, y, color, s=60, lw=2.8, definition=tm_definition)   # left: folded fraction
        handles.append((h, f"{label} (Tm {Tm:.0f} K)"))
        ax2.plot(np.arange(len(helix_T)), helix_T, color=color, lw=2 if pdb == wt else 3.2)
    ax2.axvline(mut_idx, color="red", lw=2.5)                          # mutation site
    ax1.set_xlabel("Temperature (K)", fontsize=D_LABEL)
    ax1.set_ylabel("Folded fraction", fontsize=D_LABEL)
    ax1.set_ylim(-0.05, 1.05)
    ax1.legend(*zip(*handles), fontsize=D_LEGEND, ncol=2, frameon=False, loc="lower left",
               bbox_to_anchor=(-0.05, 1.0), handlelength=1.3, columnspacing=1.2)   # shared by the row
    ax2.set_xlabel(f"Residue ({PM_T_RES} K)", fontsize=D_LABEL)
    ax2.set_ylabel("Helix freq.", fontsize=D_LABEL)
    ax2.set_ylim(0, 1)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=D_TICK)
        style(ax)


def panel_bars(ax, stab_dir):
    s = pd.concat([pd.read_csv(stab_dir / f"stability_{T}K_summary.csv").assign(T=T) for T in BAR_TEMPS])
    s = s[s.kind == "vs_ddg_exp"].set_index(["T", "change", "model"])
    neg = s.spearman_rho < 0                  # |rho|: mirror negative correlations and their CIs above zero
    s["rho"] = s.spearman_rho.abs()
    s["lo"] = np.where(neg, -s.rho_ci_high, s.rho_ci_low)
    s["hi"] = np.where(neg, -s.rho_ci_low, s.rho_ci_high)
    w, gap = 0.2, 0.14                        # bar width; gap between the measures of one temperature
    pair = 2 * w + 0.02                       # the two models' bars, with a small gap between them
    group = len(CHANGES) * pair + (len(CHANGES) - 1) * gap
    spacing = group + 0.5                     # distance between temperature groups
    ax.set_facecolor(SURFACE)
    for t, T in enumerate(BAR_TEMPS):
        start = t * spacing
        for m, (chg, (short, color)) in enumerate(CHANGES.items()):
            center = start + m * (pair + gap) + pair / 2
            for k, (model, (name, hatch)) in enumerate(MODELS.items()):
                r = s.loc[(T, chg, model)]
                pos = center + (k - 0.5) * (w + 0.02)
                ax.bar(pos, r.rho, width=w, color=color, hatch=hatch, edgecolor=SURFACE, linewidth=0, zorder=2)
                ax.errorbar(pos, r.rho, yerr=[[r.rho - r.lo], [r.hi - r.rho]], fmt="none", ecolor=INK_2,
                            elinewidth=1.6, capsize=3, zorder=3)
        ax.text(start + group / 2, -0.04, f"{T} K", ha="center", va="top",
                fontsize=plt.rcParams["axes.labelsize"], color=INK,
                transform=mtransforms.blended_transform_factory(ax.transData, ax.transAxes))
        if t:
            ax.axvline(start - 0.25, color="#d9d8d4", lw=1, zorder=0)
    n = s.n.unique()
    ax.text(1.0, 1.0, f"n = {'/'.join(str(int(v)) for v in n)} mutants", transform=ax.transAxes, ha="right",
            va="top", color=INK_2)
    ax.set_xticks([])
    ax.set_ylim(min(0, s.lo.min() - 0.02), np.ceil(10 * s.hi.max()) / 10)   # room for CIs that cross zero
    ax.axhline(0, color=INK, lw=1.2, zorder=2)
    ax.grid(axis="y", color="#e5e4e0", lw=1, zorder=0)
    style(ax)
    ax.set_ylabel(r"Spearman $\rho$ with $\Delta\Delta$G$_{exp}$", color=INK)
    handles = [Patch(facecolor=color, label=f"{short} (expected {EXPECTED[chg]})")
               for chg, (short, color) in CHANGES.items()]
    handles += [Patch(facecolor="#8a8984", hatch=hatch, edgecolor=SURFACE, linewidth=0, label=name)
                for name, hatch in MODELS.values()]
    ax.legend(handles=handles, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              handlelength=1.4, handletextpad=0.5, columnspacing=0.9, fontsize=23)


def panel_structure(ax, image, name, show_slots):
    """A structure image, or an empty slot for one."""
    ax.set_xticks([])
    ax.set_yticks([])
    if image:
        ax.imshow(plt.imread(image))
        ax.axis("off")
    elif show_slots:
        for spine in ax.spines.values():
            spine.set(linestyle="--", color="#c3c2b7")
        ax.text(0.5, 0.5, "structure\n" + name.replace(" / ", "\n"), transform=ax.transAxes, ha="center",
                va="center", color=INK_2, fontsize=20)
    else:
        ax.axis("off")


def build(data_root=DATA_ROOT, structures=None, show_slots=True, tm_definition="fit"):
    """Draw the figure and return it (the notebook calls this; main() saves what it returns)."""
    root = Path(data_root)
    melt = root / "all_atom_tempformer/melting"
    csv = melt / "tm_ss_tempformer1000_vs_asamt.csv"
    ens_dir = melt / "melting_1000_af/tempformer1000_af_epoch175_min"
    pm_ens = melt / "point_mutation/tempformer1000_af_epoch175_min"
    pm_ref = root / "case_study/point_mutation/alphafold_structures"
    stab = root / "all_atom_tempformer/point_mutation/stability_correlation"
    images = list(structures or []) or [structure_png(root, n) for n in SLOT_RENDERS]
    images += [None] * (len(STRUCTURE_SLOTS) - len(images))

    # paper-size text: the canvas is 26 in wide, so at a 7.2 in column the sizes below print at ~0.28x
    plt.rcParams.update({"font.size": 25, "axes.labelsize": 30, "xtick.labelsize": 26, "ytick.labelsize": 26,
                         "legend.fontsize": 25, "axes.linewidth": 1.8, "xtick.major.width": 1.8,
                         "ytick.major.width": 1.8, "xtick.major.size": 7, "ytick.major.size": 7,
                         "pdf.fonttype": 42})

    # layout: top A | B (two panels) | structures (two side by side, the third centred below);
    # bottom C (wide) | D (2 x 2: one row per WT/mutant pair)
    fig = plt.figure(figsize=(26, 18))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1.3], hspace=0.55)
    top = outer[0].subgridspec(1, 2, width_ratios=[1.45, 3.5], wspace=0.3)
    top_bf = top[1].subgridspec(1, 3, width_ratios=[1, 1, 0.85], wspace=0.5)
    grid_s = top_bf[2].subgridspec(2, 1, hspace=0.08)
    bottom = outer[1].subgridspec(1, 2, width_ratios=[1.3, 1], wspace=0.32)
    grid_d = bottom[1].subgridspec(2, 2, hspace=0.95, wspace=0.6)

    ax_a = fig.add_subplot(top[0])
    ax_b = [fig.add_subplot(top_bf[0]), fig.add_subplot(top_bf[1])]
    ax_c = fig.add_subplot(bottom[0])
    ax_d = [[fig.add_subplot(grid_d[i, j]) for j in range(2)] for i in range(2)]
    s_top = grid_s[0].subgridspec(1, 2, wspace=0.05)
    ax_s = [fig.add_subplot(s_top[0]), fig.add_subplot(s_top[1]),
            fig.add_subplot(grid_s[1].subgridspec(1, 3, width_ratios=[0.5, 1, 0.5])[1])]

    panel_tm(ax_a, csv)
    panel_melting(*ax_b, csv, ens_dir, tm_definition)
    panel_bars(ax_c, stab)
    for row, pair in zip(ax_d, PAIRS):
        panel_mutation(*row, pair, pm_ens, pm_ref, tm_definition)
    for ax, name, image in zip(ax_s, STRUCTURE_SLOTS, images):
        panel_structure(ax, image, name, show_slots)

    for ax, letter, (x, y) in ((ax_a, "A", (-0.27, 1.02)), (ax_b[0], "B", (-0.36, 1.02)), (ax_c, "C", (-0.1, 1.22)),
                               (ax_d[0][0], "D", (-0.5, 1.2)), (ax_s[0], "E", (-0.2, 1.02))):
        ax.text(x, y, letter, transform=ax.transAxes, fontsize=LETTER, fontweight="bold", family="serif",
                va="bottom")
    return fig


def main():
    args = parse_args()
    fig = build(args.data_root, args.structures, not args.hide_empty_slots, args.tm_definition)
    save(fig, args.out, dpi=args.dpi)


if __name__ == "__main__":
    main()
